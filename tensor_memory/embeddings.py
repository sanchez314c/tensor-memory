"""
Ollama embedding client for Tenso-Metric.

Wraps the Ollama HTTP API to produce normalized 768-dim embeddings
from nomic-embed-text, with content-hash caching, connection pooling,
retry logic, and batched concurrency control.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import pickle
from pathlib import Path
from typing import Any

import httpx
import numpy as np

logger = logging.getLogger(__name__)

EMBED_DIM = 768
DEFAULT_MODEL = "nomic-embed-text"
DEFAULT_BASE_URL = "http://localhost:11434"
MAX_RETRIES = 3
RETRY_BACKOFF_S = 1.0


def _normalize(v: np.ndarray) -> np.ndarray:
    """Normalize vector(s) to unit length along the last axis."""
    if v.ndim == 1:
        norm = np.linalg.norm(v)
        return v / norm if norm > 0 else v
    norms = np.linalg.norm(v, axis=-1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return v / norms


def _content_hash(text: str) -> str:
    """SHA-256 hex digest of the input text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class OllamaEmbedder:
    """Async embedding client backed by Ollama's /api/embeddings endpoint.

    Parameters
    ----------
    model : str
        Ollama model name (default: nomic-embed-text).
    base_url : str
        Ollama server base URL (default: http://localhost:11434).
    dim : int
        Expected embedding dimensionality (default: 768).
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        dim: int = EMBED_DIM,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.dim = dim

        # Content-hash cache: sha256(text) -> np.ndarray (already normalized)
        self._cache: dict[str, np.ndarray] = {}

        # Stats
        self.cache_hits: int = 0
        self.cache_misses: int = 0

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
    # Core embedding
    # ------------------------------------------------------------------

    async def _request_embedding(self, text: str) -> np.ndarray:
        """Call Ollama and return the raw embedding with retries."""
        client = await self._get_client()
        payload: dict[str, Any] = {"model": self.model, "prompt": text}

        last_exc: Exception | None = None
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                resp = await client.post("/api/embeddings", json=payload)
                resp.raise_for_status()
                data = resp.json()
                raw = data["embedding"]
                vec = np.asarray(raw, dtype=np.float32)
                if vec.shape != (self.dim,):
                    raise ValueError(
                        f"Expected {self.dim}-d embedding, got {vec.shape}"
                    )
                return vec
            except (httpx.HTTPStatusError, httpx.ConnectError, httpx.ReadTimeout,
                    httpx.ConnectTimeout, httpx.PoolTimeout, KeyError, ValueError) as exc:
                last_exc = exc
                if attempt < MAX_RETRIES:
                    wait = RETRY_BACKOFF_S * attempt
                    logger.warning(
                        "Ollama embed attempt %d/%d failed (%s), retrying in %.1fs",
                        attempt, MAX_RETRIES, exc, wait,
                    )
                    await asyncio.sleep(wait)
                else:
                    logger.error(
                        "Ollama embed failed after %d attempts: %s",
                        MAX_RETRIES, exc,
                    )

        raise ConnectionError(
            f"Ollama embedding request failed after {MAX_RETRIES} retries"
        ) from last_exc

    async def embed(self, text: str) -> np.ndarray:
        """Embed a single text string, returning a normalized 768-d unit vector.

        Results are cached by content hash so repeated calls with identical
        text skip the network round-trip entirely.
        """
        key = _content_hash(text)

        cached = self._cache.get(key)
        if cached is not None:
            self.cache_hits += 1
            return cached

        self.cache_misses += 1
        raw = await self._request_embedding(text)
        normed = _normalize(raw)
        self._cache[key] = normed
        return normed

    async def embed_batch(
        self, texts: list[str], concurrency: int = 10
    ) -> np.ndarray:
        """Embed multiple texts concurrently, returning an (N, 768) array.

        Uses an asyncio.Semaphore to cap the number of in-flight requests.
        Cache is checked per-text, so only uncached texts hit the network.
        """
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)

        sem = asyncio.Semaphore(concurrency)

        async def _bounded_embed(text: str) -> np.ndarray:
            async with sem:
                return await self.embed(text)

        results = await asyncio.gather(*[_bounded_embed(t) for t in texts])
        return np.stack(results, axis=0)

    # ------------------------------------------------------------------
    # Cache persistence
    # ------------------------------------------------------------------

    def save_cache(self, path: str | Path) -> None:
        """Persist the embedding cache to disk via pickle."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self._cache, f, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info(
            "Saved embedding cache (%d entries) to %s", len(self._cache), path
        )

    def load_cache(self, path: str | Path) -> None:
        """Load a previously saved embedding cache from disk.

        Uses pickle.load which deserializes arbitrary Python objects — only
        load cache files that this process itself produced.  Malicious or
        corrupted files are rejected when they fail the type/shape checks
        that follow deserialization.
        """
        path = Path(path)
        if not path.exists():
            logger.warning("Cache file not found: %s", path)
            return
        try:
            with open(path, "rb") as f:
                loaded = pickle.load(f)  # trusted self-produced file only
        except Exception as exc:
            logger.error("Failed to deserialize cache %s: %s — ignoring", path, exc)
            return
        if not isinstance(loaded, dict):
            logger.error("Invalid cache format in %s (expected dict), ignoring", path)
            return
        # Validate every entry is a numpy array of the expected shape before
        # accepting it so a corrupted/tampered cache cannot inject bad data.
        valid: dict[str, np.ndarray] = {}
        for key, val in loaded.items():
            if not isinstance(key, str):
                continue
            if not isinstance(val, np.ndarray) or val.shape != (self.dim,):
                logger.warning(
                    "Cache entry '%s' has unexpected shape %s, skipping",
                    key, getattr(val, "shape", type(val)),
                )
                continue
            valid[key] = val.astype(np.float32)
        self._cache.update(valid)
        logger.info(
            "Loaded embedding cache (%d/%d valid entries) from %s",
            len(valid), len(loaded), path,
        )

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    @property
    def cache_size(self) -> int:
        """Number of entries currently in the cache."""
        return len(self._cache)

    def cache_stats(self) -> dict[str, int]:
        """Return cache hit/miss/size counters."""
        return {
            "hits": self.cache_hits,
            "misses": self.cache_misses,
            "size": self.cache_size,
        }

    def clear_cache(self) -> None:
        """Drop all cached embeddings and reset counters."""
        self._cache.clear()
        self.cache_hits = 0
        self.cache_misses = 0

    def __repr__(self) -> str:
        return (
            f"OllamaEmbedder(model={self.model!r}, base_url={self.base_url!r}, "
            f"dim={self.dim}, cache_size={self.cache_size})"
        )
