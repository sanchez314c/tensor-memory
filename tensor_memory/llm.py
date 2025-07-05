"""
Ollama LLM chat client for Tenso-Metric.

Wraps the Ollama HTTP API to provide async chat completion with model
auto-detection, streaming support, and connection pooling.
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncGenerator
from typing import Any

import httpx

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "http://localhost:11434"

# Model preference order for auto-detection (highest priority first).
# Only chat/instruct models — embedding models are skipped.
_MODEL_PRIORITY = [
    "llama3",
    "llama3.1",
    "llama3.2",
    "qwen3",
    "gemma3",
    "mistral",
]

_EMBED_KEYWORDS = {"embed", "embedding", "nomic-embed"}


def _is_embed_model(name: str) -> bool:
    """Return True if the model name looks like an embedding model."""
    lower = name.lower()
    return any(kw in lower for kw in _EMBED_KEYWORDS)


class OllamaLLM:
    """Async LLM chat client backed by Ollama's /api/chat endpoint.

    Parameters
    ----------
    base_url : str
        Ollama server base URL (default: http://localhost:11434).
    default_model : str | None
        Model to use when none is passed to chat methods. If None, the
        best available model is auto-detected on first use.
    """

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        default_model: str | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.default_model = default_model

        # Shared async HTTP client with connection pooling
        self._client: httpx.AsyncClient | None = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def _get_client(self) -> httpx.AsyncClient:
        """Lazily create the shared httpx client with connection pooling."""
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=httpx.Timeout(60.0, connect=10.0),
                limits=httpx.Limits(
                    max_connections=20,
                    max_keepalive_connections=10,
                ),
            )
        return self._client

    async def close(self) -> None:
        """Shut down the underlying HTTP client."""
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    # ------------------------------------------------------------------
    # Model discovery
    # ------------------------------------------------------------------

    async def list_models(self) -> list[dict[str, Any]]:
        """List models available on the Ollama server.

        Returns a list of dicts with keys: name, size, modified_at.
        """
        client = await self._get_client()
        try:
            resp = await client.get("/api/tags", timeout=5.0)
            resp.raise_for_status()
        except httpx.ConnectError as exc:
            raise ConnectionError(
                f"Cannot connect to Ollama at {self.base_url}"
            ) from exc
        except httpx.TimeoutException as exc:
            raise ConnectionError(
                f"Timeout listing models from Ollama at {self.base_url}"
            ) from exc

        data = resp.json()
        models = data.get("models", [])
        return [
            {
                "name": m.get("name", ""),
                "size": m.get("size", 0),
                "modified_at": m.get("modified_at", ""),
            }
            for m in models
        ]

    async def detect_model(self) -> str:
        """Auto-detect the best available chat model.

        Checks installed models against the priority list, skipping any
        embedding-only models. Falls back to the first non-embed model.

        Raises
        ------
        RuntimeError
            If no suitable chat model is found.
        """
        models = await self.list_models()
        names = [m["name"] for m in models if not _is_embed_model(m["name"])]

        if not names:
            raise RuntimeError(
                "No chat models found on Ollama. Install one with: "
                "ollama pull llama3"
            )

        # Strip tag suffix for matching (e.g. "llama3:8b" -> "llama3")
        name_bases = {n.split(":")[0]: n for n in names}

        for preferred in _MODEL_PRIORITY:
            if preferred in name_bases:
                detected = name_bases[preferred]
                logger.info("Auto-detected chat model: %s", detected)
                return detected

        # Nothing from the priority list — take whatever is available
        fallback = names[0]
        logger.info("Using fallback chat model: %s", fallback)
        return fallback

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _resolve_model(self, model: str | None) -> str:
        """Resolve which model to use, auto-detecting if needed."""
        if model is not None:
            return model
        if self.default_model is not None:
            return self.default_model
        detected = await self.detect_model()
        self.default_model = detected
        return detected

    # ------------------------------------------------------------------
    # Chat
    # ------------------------------------------------------------------

    async def chat(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        temperature: float = 0.7,
    ) -> str:
        """Send a chat completion request and return the assistant's reply.

        Parameters
        ----------
        messages : list[dict]
            Conversation history as [{role, content}, ...].
        model : str | None
            Model to use. Falls back to default_model or auto-detect.
        temperature : float
            Sampling temperature (default: 0.7).

        Returns
        -------
        str
            The assistant message content.
        """
        resolved = await self._resolve_model(model)
        client = await self._get_client()

        payload: dict[str, Any] = {
            "model": resolved,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature},
        }

        try:
            resp = await client.post("/api/chat", json=payload)
            resp.raise_for_status()
        except httpx.ConnectError as exc:
            raise ConnectionError(
                f"Cannot connect to Ollama at {self.base_url}"
            ) from exc
        except httpx.TimeoutException as exc:
            raise ConnectionError(
                f"Chat request timed out (model={resolved})"
            ) from exc

        data = resp.json()
        return data.get("message", {}).get("content", "")

    async def chat_stream(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        temperature: float = 0.7,
    ) -> AsyncGenerator[str, None]:
        """Stream a chat completion, yielding token chunks as they arrive.

        Parameters
        ----------
        messages : list[dict]
            Conversation history as [{role, content}, ...].
        model : str | None
            Model to use. Falls back to default_model or auto-detect.
        temperature : float
            Sampling temperature (default: 0.7).

        Yields
        ------
        str
            Individual token chunks from the assistant's response.
        """
        resolved = await self._resolve_model(model)
        client = await self._get_client()

        payload: dict[str, Any] = {
            "model": resolved,
            "messages": messages,
            "stream": True,
            "options": {"temperature": temperature},
        }

        try:
            async with client.stream("POST", "/api/chat", json=payload) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line.strip():
                        continue
                    try:
                        chunk = json.loads(line)
                    except json.JSONDecodeError:
                        logger.warning(
                            "Skipping malformed JSON line in stream: %.120s", line
                        )
                        continue
                    token = chunk.get("message", {}).get("content", "")
                    if token:
                        yield token
        except httpx.ConnectError as exc:
            raise ConnectionError(
                f"Cannot connect to Ollama at {self.base_url}"
            ) from exc
        except httpx.TimeoutException as exc:
            raise ConnectionError(
                f"Stream request timed out (model={resolved})"
            ) from exc

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"OllamaLLM(base_url={self.base_url!r}, "
            f"default_model={self.default_model!r})"
        )
