"""
API routes for the Tenso-Metric engine.

All endpoints are async and use Pydantic models for request/response validation.
"""

from __future__ import annotations

import asyncio
import hashlib
import time
from typing import Any

import numpy as np
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from tensor_memory.engine import TensoMetricEngine

router = APIRouter()


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------

class AddMemoryRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=32768)
    tags: list[str] | None = None
    source: str | None = Field(default=None, max_length=64)
    metadata: dict[str, Any] | None = None


class AddMemoryResponse(BaseModel):
    id: str
    text: str
    importance: float
    tags: list[str]


class BatchMemoryRequest(BaseModel):
    texts: list[str]
    tags: list[list[str]] | None = None


class BatchMemoryResponse(BaseModel):
    count: int
    ids: list[str]


class QueryRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=32768)
    context: list[str] | None = None
    use_geodesic: bool | None = None
    hops: int | None = Field(default=None, ge=1, le=10)
    top_k: int = Field(default=10, ge=1, le=100)


class QueryResultItem(BaseModel):
    id: str
    text: str
    score: float
    breakdown: dict[str, float]
    hop: int
    tags: list[str]


class QueryResponse(BaseModel):
    results: list[QueryResultItem]
    query_time_ms: float
    stats: dict[str, Any]


class CompareRequest(BaseModel):
    text: str
    context: list[str] | None = None
    top_k: int = 10


class CompareResponse(BaseModel):
    baseline: list[QueryResultItem]
    tenso_metric: list[QueryResultItem]
    improvement: dict[str, float]


class FeedbackRequest(BaseModel):
    query: str
    good_ids: list[str]
    bad_ids: list[str]


class FeedbackResponse(BaseModel):
    loss: float
    metric_steps: int


class RuleRequest(BaseModel):
    text: str
    boost: float = 0.15


class RuleResponse(BaseModel):
    status: str
    anchor_count: int


class CompactRequest(BaseModel):
    messages: list[dict[str, Any]]
    token_budget: int | None = None


class CompactResponse(BaseModel):
    core_messages: list[dict[str, Any]]
    horizon_summaries: list[dict[str, Any]]
    archived_ids: list[str]
    tokens_saved: int
    original_count: int
    retained_count: int


class MemoryDetailResponse(BaseModel):
    id: str
    text: str
    importance: float
    tags: list[str]
    source: str
    metadata: dict[str, Any]
    timestamp: float


class HealthResponse(BaseModel):
    status: str
    memory_count: int
    version: str


class UmapPoint(BaseModel):
    x: float
    y: float
    id: str
    text_preview: str
    topic: str
    importance: float


class UmapResponse(BaseModel):
    points: list[UmapPoint]
    query_point: dict[str, float] | None = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_engine(request: Request) -> TensoMetricEngine:
    """Pull the engine instance from app state."""
    engine = request.app.state.engine
    if engine is None:
        raise HTTPException(status_code=503, detail="Engine not initialized")
    return engine


def _result_to_item(r) -> QueryResultItem:
    """Convert a RetrievalResult into an API response item."""
    return QueryResultItem(
        id=r.memory.id,
        text=r.memory.text,
        score=r.score,
        breakdown=r.breakdown,
        hop=r.hop_number,
        tags=r.memory.tags,
    )


def _compute_store_hash(engine: TensoMetricEngine) -> str:
    """Quick hash of store state for cache invalidation."""
    count = engine.store.count
    if count == 0:
        return "empty"
    last_id = engine.store.memories[-1].id if engine.store.memories else ""
    return hashlib.md5(f"{count}:{last_id}".encode(), usedforsecurity=False).hexdigest()


# UMAP cache — protected by an asyncio lock to prevent concurrent recomputes.
_umap_cache: dict[str, Any] = {"hash": None, "points": None}
_umap_lock: asyncio.Lock = asyncio.Lock()


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.post("/api/memories", response_model=AddMemoryResponse)
async def add_memory(body: AddMemoryRequest, request: Request):
    engine = _get_engine(request)
    try:
        memory = await engine.add_memory(
            text=body.text,
            tags=body.tags or [],
            source=body.source or "user",
            metadata=body.metadata or {},
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to add memory: {e}") from e

    return AddMemoryResponse(
        id=memory.id,
        text=memory.text,
        importance=memory.importance,
        tags=memory.tags,
    )


@router.post("/api/memories/batch", response_model=BatchMemoryResponse)
async def add_memories_batch(body: BatchMemoryRequest, request: Request):
    engine = _get_engine(request)
    if len(body.texts) == 0:
        raise HTTPException(status_code=400, detail="texts list is empty")

    try:
        memories = await engine.add_memories_batch(
            texts=body.texts,
            tags_list=body.tags,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch add failed: {e}") from e

    return BatchMemoryResponse(
        count=len(memories),
        ids=[m.id for m in memories],
    )


@router.post("/api/query", response_model=QueryResponse)
async def query_memories(body: QueryRequest, request: Request):
    engine = _get_engine(request)
    start = time.time()

    try:
        results = await engine.query(
            text=body.text,
            context=body.context,
            use_geodesic=body.use_geodesic,
            hops=body.hops,
            top_k=body.top_k,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query failed: {e}") from e

    elapsed_ms = (time.time() - start) * 1000.0

    return QueryResponse(
        results=[_result_to_item(r) for r in results],
        query_time_ms=round(elapsed_ms, 2),
        stats=engine.get_stats(),
    )


@router.post("/api/query/compare", response_model=CompareResponse)
async def query_compare(body: CompareRequest, request: Request):
    engine = _get_engine(request)

    try:
        baseline_results = await engine.query_baseline(
            text=body.text, top_k=body.top_k
        )
        tenso_results = await engine.query(
            text=body.text,
            context=body.context,
            top_k=body.top_k,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Compare query failed: {e}") from e

    baseline_items = [_result_to_item(r) for r in baseline_results]
    tenso_items = [_result_to_item(r) for r in tenso_results]

    # Compute improvement metrics
    baseline_ids = {item.id for item in baseline_items}
    tenso_ids = {item.id for item in tenso_items}

    # Recall difference: how many tenso results are NOT in baseline
    if len(tenso_ids) > 0:
        new_in_tenso = len(tenso_ids - baseline_ids)
        recall_diff = new_in_tenso / len(tenso_ids)
    else:
        recall_diff = 0.0

    baseline_avg = (
        sum(item.score for item in baseline_items) / len(baseline_items)
        if baseline_items
        else 0.0
    )
    tenso_avg = (
        sum(item.score for item in tenso_items) / len(tenso_items)
        if tenso_items
        else 0.0
    )
    avg_score_diff = tenso_avg - baseline_avg

    return CompareResponse(
        baseline=baseline_items,
        tenso_metric=tenso_items,
        improvement={
            "recall_diff": round(recall_diff, 4),
            "avg_score_diff": round(avg_score_diff, 4),
        },
    )


@router.post("/api/feedback", response_model=FeedbackResponse)
async def submit_feedback(body: FeedbackRequest, request: Request):
    engine = _get_engine(request)

    if not body.good_ids or not body.bad_ids:
        raise HTTPException(
            status_code=400,
            detail="Both good_ids and bad_ids must be non-empty",
        )

    try:
        loss = await engine.feedback(
            query_text=body.query,
            good_ids=body.good_ids,
            bad_ids=body.bad_ids,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Feedback failed: {e}") from e

    return FeedbackResponse(
        loss=float(loss),
        metric_steps=engine.metric.training_steps,
    )


@router.post("/api/rules", response_model=RuleResponse)
async def add_rule(body: RuleRequest, request: Request):
    engine = _get_engine(request)

    try:
        await engine.encode_rule_text(text=body.text, boost=body.boost)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Rule encoding failed: {e}") from e

    return RuleResponse(
        status="encoded",
        anchor_count=len(engine.lambda_layer.anchors),
    )


@router.get("/api/metrics")
async def get_metrics(request: Request):
    engine = _get_engine(request)
    stats = engine.get_stats()
    # Convert any numpy types to native Python for JSON serialization
    return _sanitize_for_json(stats)


@router.get("/api/health", response_model=HealthResponse)
async def health_check(request: Request):
    engine = _get_engine(request)
    return HealthResponse(
        status="ok",
        memory_count=engine.store.count,
        version="0.1.0",
    )


@router.post("/api/compact", response_model=CompactResponse)
async def compact_context(body: CompactRequest, request: Request):
    engine = _get_engine(request)

    messages = body.messages
    if not messages:
        raise HTTPException(status_code=400, detail="messages list is empty")

    try:
        # Compute importance scores for the messages
        scored_messages = []
        for i, msg in enumerate(messages):
            scored_messages.append({
                "role": msg.get("role", "user"),
                "content": msg.get("content", ""),
                "turn": msg.get("turn", i),
            })

        importance = engine.stress_energy.compute_importance(
            scored_messages, current_turn=len(scored_messages)
        )

        # If token budget was provided, temporarily override the compactor setting
        original_max = engine.compactor.max_tokens
        if body.token_budget is not None:
            engine.compactor.max_tokens = body.token_budget

        result = engine.compact_context(messages, importance)

        # Restore original setting
        if body.token_budget is not None:
            engine.compactor.max_tokens = original_max

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Compaction failed: {e}") from e

    return CompactResponse(
        core_messages=result.core_messages,
        horizon_summaries=result.horizon_summaries,
        archived_ids=result.archived_ids,
        tokens_saved=result.tokens_saved,
        original_count=result.original_count,
        retained_count=result.retained_count,
    )


@router.get("/api/memories/{memory_id}", response_model=MemoryDetailResponse)
async def get_memory(memory_id: str, request: Request):
    engine = _get_engine(request)
    memory = engine.store.get_by_id(memory_id)
    if memory is None:
        raise HTTPException(status_code=404, detail=f"Memory {memory_id} not found")

    return MemoryDetailResponse(
        id=memory.id,
        text=memory.text,
        importance=memory.importance,
        tags=memory.tags,
        source=memory.source,
        metadata=memory.metadata,
        timestamp=memory.timestamp,
    )


@router.get("/api/umap", response_model=UmapResponse)
async def get_umap(request: Request):
    engine = _get_engine(request)

    if engine.store.count == 0:
        return UmapResponse(points=[], query_point=None)

    current_hash = _compute_store_hash(engine)

    # Fast path: return cached result if store hasn't changed.
    if _umap_cache["hash"] == current_hash and _umap_cache["points"] is not None:
        return UmapResponse(points=_umap_cache["points"], query_point=None)

    # Serialize concurrent UMAP recomputes with an async lock.
    async with _umap_lock:
        # Re-check inside lock — another request may have computed it already.
        if _umap_cache["hash"] == current_hash and _umap_cache["points"] is not None:
            return UmapResponse(points=_umap_cache["points"], query_point=None)

        embeddings = engine.store.embeddings
        memories = engine.store.memories

        if embeddings is None or len(memories) == 0:
            return UmapResponse(points=[], query_point=None)

        n_samples = embeddings.shape[0]

        # UMAP needs at least 2 samples
        if n_samples < 2:
            points = [
                UmapPoint(
                    x=0.0,
                    y=0.0,
                    id=memories[0].id,
                    text_preview=memories[0].text[:80],
                    topic=memories[0].tags[0] if memories[0].tags else "general",
                    importance=memories[0].importance,
                )
            ]
            _umap_cache["hash"] = current_hash
            _umap_cache["points"] = points
            return UmapResponse(points=points, query_point=None)

        try:
            import umap

            n_neighbors = min(15, n_samples - 1)
            reducer = umap.UMAP(
                n_components=2,
                n_neighbors=n_neighbors,
                min_dist=0.1,
                metric="cosine",
                random_state=42,
            )
            coords = reducer.fit_transform(embeddings)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"UMAP computation failed: {e}") from e

        points = []
        for i, mem in enumerate(memories):
            points.append(
                UmapPoint(
                    x=float(coords[i, 0]),
                    y=float(coords[i, 1]),
                    id=mem.id,
                    text_preview=mem.text[:80],
                    topic=mem.tags[0] if mem.tags else "general",
                    importance=mem.importance,
                )
            )

        _umap_cache["hash"] = current_hash
        _umap_cache["points"] = points

    return UmapResponse(points=points, query_point=None)


# ---------------------------------------------------------------------------
# JSON sanitization helper
# ---------------------------------------------------------------------------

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
