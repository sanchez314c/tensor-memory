"""
Chat API for the Tenso-Metric engine.

Connects the Tenso-Metric retrieval pipeline to an Ollama LLM,
providing a memory-augmented conversational interface with A/B
comparison, lambda-intent detection, and feedback endpoints.
"""

from __future__ import annotations

import logging
import time
from typing import Any
from uuid import uuid4

import numpy as np
from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel

from tensor_memory.auto_tagger import detect_lambda_intent, extract_tags
from tensor_memory.engine import TensoMetricEngine
from tensor_memory.llm import OllamaLLM

logger = logging.getLogger(__name__)

chat_router = APIRouter()

# Max metrics snapshots retained in memory.
_METRICS_HISTORY_CAP = 500

# Max session history messages sent to the LLM.
_SESSION_WINDOW = 10


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None
    ab_mode: bool = False
    model: str | None = None


class RetrievalItem(BaseModel):
    id: str
    text: str
    score: float
    breakdown: dict[str, float]
    hop: int
    tags: list[str]


class ChatResponse(BaseModel):
    response: str
    session_id: str
    turn: int
    retrieval: list[RetrievalItem]
    baseline: list[RetrievalItem] | None = None
    lambda_event: dict | None = None
    stats: dict


class ChatFeedbackRequest(BaseModel):
    session_id: str
    query_text: str
    good_ids: list[str]
    bad_ids: list[str]


class ChatFeedbackResponse(BaseModel):
    loss: float
    metric_steps: int


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_engine(request: Request) -> TensoMetricEngine:
    """Pull the engine instance from app state."""
    engine = getattr(request.app.state, "engine", None)
    if engine is None:
        raise HTTPException(status_code=503, detail="Engine not initialized")
    return engine


def _get_llm(request: Request) -> OllamaLLM:
    """Pull the LLM client from app state."""
    llm = getattr(request.app.state, "llm", None)
    if llm is None:
        raise HTTPException(status_code=503, detail="LLM client not initialized")
    return llm


def _get_sessions(request: Request) -> dict[str, list[dict[str, str]]]:
    """Get or initialize the chat sessions dict on app state."""
    if not hasattr(request.app.state, "chat_sessions"):
        request.app.state.chat_sessions = {}
    return request.app.state.chat_sessions


def _get_metrics_history(request: Request) -> list[dict[str, Any]]:
    """Get or initialize the metrics history list on app state."""
    if not hasattr(request.app.state, "metrics_history"):
        request.app.state.metrics_history = []
    return request.app.state.metrics_history


def _result_to_item(r) -> RetrievalItem:
    """Convert a RetrievalResult into an API response item."""
    return RetrievalItem(
        id=r.memory.id,
        text=r.memory.text,
        score=r.score,
        breakdown=r.breakdown,
        hop=r.hop_number,
        tags=r.memory.tags,
    )


def _sanitize_for_json(obj: Any) -> Any:
    """Recursively convert numpy types to native Python types."""
    if isinstance(obj, dict):
        return {k: _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(item) for item in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@chat_router.post("/api/chat", response_model=ChatResponse)
async def chat(body: ChatRequest, request: Request):
    """Main chat endpoint: memory-augmented LLM conversation."""
    engine = _get_engine(request)
    llm = _get_llm(request)
    sessions = _get_sessions(request)
    metrics_history = _get_metrics_history(request)

    # 1. Resolve session
    session_id = body.session_id or uuid4().hex[:12]
    if session_id not in sessions:
        sessions[session_id] = []
    history = sessions[session_id]
    turn = len(history)

    # 2. Extract tags from user message
    tags = extract_tags(body.message)

    # 3. Store user message as memory
    try:
        await engine.add_memory(
            text=body.message,
            metadata={
                "role": "user",
                "turn": turn,
                "session_id": session_id,
            },
            tags=tags,
            source="chat",
        )
    except Exception as exc:
        logger.exception("Failed to store user memory: %s", exc)
        raise HTTPException(
            status_code=500, detail=f"Failed to store user memory: {exc}"
        ) from exc

    # 4. Check for lambda intent
    lambda_event = None
    intent = detect_lambda_intent(body.message)
    if intent is not None:
        try:
            await engine.encode_rule_text(intent["rule_text"], intent["boost"])
            lambda_event = intent
            logger.info(
                "Lambda intent encoded: trigger=%s boost=%.2f",
                intent["trigger"],
                intent["boost"],
            )
        except Exception as exc:
            logger.warning("Lambda encoding failed (non-fatal): %s", exc)
            lambda_event = {"error": str(exc), **intent}

    # 5. Build context from last 3 user messages for curvature
    user_msgs = [m["content"] for m in history if m["role"] == "user"]
    context_texts = user_msgs[-3:] if user_msgs else []

    # 6. Retrieve memories
    try:
        results = await engine.query(
            text=body.message,
            context=context_texts or None,
            top_k=5,
        )
    except Exception as exc:
        logger.exception("Memory retrieval failed: %s", exc)
        raise HTTPException(
            status_code=500, detail=f"Memory retrieval failed: {exc}"
        ) from exc

    retrieval_items = [_result_to_item(r) for r in results]

    # 7. Baseline retrieval for A/B comparison
    baseline_items = None
    if body.ab_mode:
        try:
            baseline_results = await engine.query_baseline(
                text=body.message, top_k=5
            )
            baseline_items = [_result_to_item(r) for r in baseline_results]
        except Exception as exc:
            logger.warning("Baseline query failed (non-fatal): %s", exc)

    # 8. Build system prompt with retrieved memories
    memory_lines = []
    for r in results:
        memory_lines.append(f"- [{r.score:.3f}] {r.memory.text}")
    memory_block = "\n".join(memory_lines) if memory_lines else "(none)"

    system_prompt = (
        "You are a helpful assistant with access to a memory system. "
        "Here are relevant memories retrieved for this conversation:\n\n"
        f"{memory_block}\n\n"
        "Use these memories to inform your response when relevant. "
        "If none are relevant, respond normally."
    )

    # 9. Build messages for LLM
    system_msg = {"role": "system", "content": system_prompt}
    recent_history = history[-_SESSION_WINDOW:]
    user_msg = {"role": "user", "content": body.message}
    msgs = [system_msg, *recent_history, user_msg]

    # 10. Call LLM
    try:
        response_text = await llm.chat(messages=msgs, model=body.model)
    except ConnectionError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"LLM connection failed: {exc}",
        ) from exc
    except Exception as exc:
        logger.exception("LLM chat failed: %s", exc)
        raise HTTPException(
            status_code=500, detail=f"LLM chat failed: {exc}"
        ) from exc

    # 11. Store assistant response as memory
    assistant_tags = extract_tags(response_text)
    try:
        await engine.add_memory(
            text=response_text,
            metadata={
                "role": "assistant",
                "turn": turn + 1,
                "session_id": session_id,
            },
            tags=assistant_tags,
            source="chat",
        )
    except Exception as exc:
        logger.warning("Failed to store assistant memory (non-fatal): %s", exc)

    # 12. Append to session history
    history.append({"role": "user", "content": body.message})
    history.append({"role": "assistant", "content": response_text})

    # 13. Record metrics snapshot
    stats = _sanitize_for_json(engine.get_stats())
    snapshot = {
        "timestamp": time.time(),
        "session_id": session_id,
        "turn": turn,
        "retrieval_count": len(results),
        "lambda_event": lambda_event is not None,
        **stats,
    }
    metrics_history.append(snapshot)
    if len(metrics_history) > _METRICS_HISTORY_CAP:
        # Trim oldest entries
        del metrics_history[: len(metrics_history) - _METRICS_HISTORY_CAP]

    return ChatResponse(
        response=response_text,
        session_id=session_id,
        turn=turn,
        retrieval=retrieval_items,
        baseline=baseline_items,
        lambda_event=lambda_event,
        stats=stats,
    )


@chat_router.post("/api/chat/feedback", response_model=ChatFeedbackResponse)
async def chat_feedback(body: ChatFeedbackRequest, request: Request):
    """Submit feedback on retrieved memories to train the metric layer."""
    engine = _get_engine(request)

    if not body.good_ids or not body.bad_ids:
        raise HTTPException(
            status_code=400,
            detail="Both good_ids and bad_ids must be non-empty",
        )

    try:
        loss = await engine.feedback(
            query_text=body.query_text,
            good_ids=body.good_ids,
            bad_ids=body.bad_ids,
        )
    except Exception as exc:
        logger.exception("Feedback failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Feedback failed: {exc}") from exc

    return ChatFeedbackResponse(
        loss=float(loss),
        metric_steps=engine.metric.training_steps,
    )


@chat_router.get("/api/chat/sessions/{session_id}")
async def get_session(session_id: str, request: Request):
    """Return the message history for a session."""
    sessions = _get_sessions(request)
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail=f"Session {session_id} not found")
    return {"session_id": session_id, "messages": sessions[session_id]}


@chat_router.delete("/api/chat/sessions/{session_id}")
async def delete_session(session_id: str, request: Request):
    """Clear a session's history."""
    sessions = _get_sessions(request)
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail=f"Session {session_id} not found")
    del sessions[session_id]
    return {"status": "deleted", "session_id": session_id}


@chat_router.get("/api/models")
async def list_models(request: Request):
    """List available Ollama models."""
    llm = _get_llm(request)
    try:
        models = await llm.list_models()
    except ConnectionError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Cannot reach Ollama: {exc}",
        ) from exc
    except Exception as exc:
        logger.exception("Model listing failed: %s", exc)
        raise HTTPException(
            status_code=500, detail=f"Model listing failed: {exc}"
        ) from exc
    return {"models": models}


@chat_router.get("/api/metrics/history")
async def metrics_history(
    request: Request,
    limit: int = Query(default=100, ge=1, le=500),
):
    """Return the last N metrics snapshots."""
    history = _get_metrics_history(request)
    return {"snapshots": history[-limit:], "total": len(history)}
