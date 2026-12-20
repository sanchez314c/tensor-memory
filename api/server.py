"""
Tenso-Metric FastAPI Server.

Initializes the TensoMetricEngine on startup, serves the web UI,
and exposes the full REST API via routes.py.

Run: uvicorn api.server:app --host 0.0.0.0 --port 8765 --reload
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from api.chat import chat_router
from api.routes import router
from tensor_memory import __version__
from tensor_memory.engine import TensoMetricEngine
from tensor_memory.llm import OllamaLLM
from tensor_memory.types import EngineConfig

logger = logging.getLogger("tenso-metric")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
STATE_DIR = PROJECT_ROOT / "data" / "state"
WEB_DIR = PROJECT_ROOT / "web"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize engine on startup, save state on shutdown."""
    logger.info("Initializing TensoMetricEngine...")

    config = EngineConfig(
        model=os.environ.get("TENSO_MODEL", "nomic-embed-text"),
        ollama_url=os.environ.get("OLLAMA_URL", "http://localhost:11434"),
    )
    engine = TensoMetricEngine(config=config)

    # Load persisted state if it exists
    state_path = str(STATE_DIR)
    if STATE_DIR.exists():
        logger.info("Loading state from %s", state_path)
        try:
            engine.load_state(state_path)
            logger.info(
                "State loaded: %d memories, %d metric steps",
                engine.store.count,
                engine.metric.training_steps,
            )
        except Exception as e:
            logger.warning("Failed to load state (starting fresh): %s", e)
    else:
        logger.info("No saved state found, starting fresh")

    app.state.engine = engine

    # Initialize LLM client
    ollama_url = os.environ.get("OLLAMA_URL", "http://localhost:11434")
    chat_model = os.environ.get("TENSO_CHAT_MODEL", None)
    llm = OllamaLLM(base_url=ollama_url, default_model=chat_model)
    app.state.llm = llm
    app.state.chat_sessions = {}
    app.state.metrics_history = []
    logger.info("LLM client initialized (model: %s)", chat_model or "auto-detect")
    logger.info("Engine ready")

    yield

    # Shutdown: persist state
    logger.info("Saving engine state...")
    try:
        engine.save_state(state_path)
        logger.info("State saved to %s", state_path)
    except Exception as e:
        logger.error("Failed to save state on shutdown: %s", e)


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Tenso-Metric",
    description="Retrieval engine inspired by the Einstein Field Equations",
    version=__version__,
    lifespan=lifespan,
)

# CORS — configurable via TENSO_CORS_ORIGINS env var (comma-separated).
# Defaults to localhost origins only.  Set to "*" explicitly in env to open
# for development, but this should not be the default.
_cors_env = os.environ.get("TENSO_CORS_ORIGINS", "")
if _cors_env.strip() == "*":
    _cors_origins: list[str] = ["*"]
elif _cors_env.strip():
    _cors_origins = [o.strip() for o in _cors_env.split(",") if o.strip()]
else:
    _cors_origins = [
        "http://localhost",
        "http://127.0.0.1",
        "http://localhost:8765",
        "http://127.0.0.1:8765",
    ]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)

# Include API routes
app.include_router(router)
app.include_router(chat_router)

# Mount static files from web/ directory
if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.get("/")
async def serve_index():
    """Serve the web UI."""
    index_path = WEB_DIR / "index.html"
    if not index_path.exists():
        return {"message": "Tenso-Metric API is running. No web UI found at web/index.html."}
    return FileResponse(str(index_path))
