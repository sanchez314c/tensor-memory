"""
NumPy-backed vector store for Tenso-Metric.

Brute-force similarity search over a contiguous float32 embedding matrix.
No external vector DB dependencies -- just NumPy and raw speed.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np

from tensor_memory.types import Memory, RetrievalResult


class VectorStore:
    """Brute-force vector store with cosine similarity search."""

    def __init__(self, dim: int = 768) -> None:
        self.dim = dim
        self.embeddings: np.ndarray | None = None
        self.memories: list[Memory] = []

    # ------------------------------------------------------------------
    # Insertion
    # ------------------------------------------------------------------

    def add(self, memory: Memory, embedding: np.ndarray) -> None:
        """Add a single memory with its embedding vector."""
        vec = self._normalize(embedding.astype(np.float32).reshape(1, -1))

        if self.embeddings is None:
            self.embeddings = vec
        else:
            self.embeddings = np.vstack([self.embeddings, vec])

        self.memories.append(memory)

    def add_batch(self, memories: list[Memory], embeddings: np.ndarray) -> None:
        """Add multiple memories at once.

        Args:
            memories: List of Memory objects.
            embeddings: 2-D array of shape (len(memories), dim).
        """
        vecs = self._normalize(embeddings.astype(np.float32).reshape(len(memories), -1))

        if self.embeddings is None:
            self.embeddings = vecs
        else:
            self.embeddings = np.vstack([self.embeddings, vecs])

        self.memories.extend(memories)

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search(
        self,
        query_vec: np.ndarray,
        k: int = 5,
        metric_fn: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    ) -> list[RetrievalResult]:
        """Return the top-k most similar memories.

        Default metric is cosine similarity via dot product on L2-normalized
        vectors.  If *metric_fn* is provided it receives
        ``(self.embeddings, query_vec)`` and must return a 1-D scores array
        of length ``self.count``.

        Args:
            query_vec: Query embedding (1-D or 2-D with single row).
            k: Number of results to return.
            metric_fn: Optional custom distance/similarity function.

        Returns:
            List of RetrievalResult sorted by descending score.
        """
        if self.embeddings is None or len(self.memories) == 0:
            return []

        q = self._normalize(query_vec.astype(np.float32).reshape(1, -1)).squeeze()

        if metric_fn is not None:
            scores = metric_fn(self.embeddings, q)
        else:
            # Cosine similarity -- embeddings are already unit-normed.
            scores = self.embeddings @ q

        # Clamp k to available count.
        k = min(k, len(self.memories))

        # Partial sort for top-k (O(n) average instead of O(n log n)).
        top_indices = np.argpartition(scores, -k)[-k:]
        # Sort the top-k slice in descending order.
        top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

        results: list[RetrievalResult] = []
        for idx in top_indices:
            results.append(
                RetrievalResult(
                    memory=self.memories[idx],
                    score=float(scores[idx]),
                    breakdown={"base_similarity": float(scores[idx])},
                )
            )
        return results

    # ------------------------------------------------------------------
    # Lookup / removal
    # ------------------------------------------------------------------

    def get_by_id(self, id: str) -> Memory | None:
        """Retrieve a memory by its ID, or None if not found."""
        for mem in self.memories:
            if mem.id == id:
                return mem
        return None

    def remove(self, id: str) -> bool:
        """Remove a memory by ID. Returns True if found and removed."""
        for i, mem in enumerate(self.memories):
            if mem.id == id:
                self.memories.pop(i)
                if self.embeddings is not None:
                    self.embeddings = np.delete(self.embeddings, i, axis=0)
                    if self.embeddings.shape[0] == 0:
                        self.embeddings = None
                return True
        return False

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def count(self) -> int:
        return len(self.memories)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        """Persist store to disk.

        Creates two files:
            <path>.npy  -- embedding matrix
            <path>.json -- memory metadata list
        """
        directory = Path(path).parent
        directory.mkdir(parents=True, exist_ok=True)

        if self.embeddings is not None:
            np.save(f"{path}.npy", self.embeddings)
        else:
            # Save an empty marker so load knows there were no embeddings.
            npy_path = Path(f"{path}.npy")
            if npy_path.exists():
                npy_path.unlink()

        meta = {
            "dim": self.dim,
            "memories": [m.to_dict() for m in self.memories],
        }
        with open(f"{path}.json", "w") as f:
            json.dump(meta, f, indent=2)

    @classmethod
    def load(cls, path: str) -> VectorStore:
        """Restore a VectorStore from disk."""
        with open(f"{path}.json") as f:
            meta = json.load(f)

        dim = meta.get("dim", 768)
        store = cls(dim=dim)
        store.memories = [Memory.from_dict(d) for d in meta["memories"]]

        npy_path = Path(f"{path}.npy")
        if npy_path.exists():
            store.embeddings = np.load(str(npy_path)).astype(np.float32)
        else:
            store.embeddings = None

        return store

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize(vecs: np.ndarray) -> np.ndarray:
        """L2-normalize rows and return a new array (does not mutate input)."""
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return vecs / norms
