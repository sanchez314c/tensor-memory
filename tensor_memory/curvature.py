"""
Context Curvature Layer (G_μν) for Tenso-Metric.

Computes a low-rank approximation of the weighted covariance structure
of conversation context embeddings. The principal directions define a
"curvature" that biases (warps) incoming queries toward the dominant
themes of the active context, improving retrieval coherence.
"""

import numpy as np


class CurvatureLayer:
    """Weighted covariance of context embeddings with truncated SVD."""

    def __init__(self, dim: int = 768, context_rank: int = 16) -> None:
        self.dim = dim
        self.context_rank = context_rank
        self.basis: np.ndarray | None = None          # (dim, rank) principal directions
        self.weights: np.ndarray | None = None         # (rank,) importance weights per direction
        self._context_embeddings: np.ndarray | None = None  # for coherence computation

    # ------------------------------------------------------------------
    # Core computation
    # ------------------------------------------------------------------

    def compute_from_context(
        self,
        context_embeddings: np.ndarray,
        importance_weights: np.ndarray,
    ) -> None:
        """Derive curvature from current conversation context.

        Parameters
        ----------
        context_embeddings : np.ndarray
            Shape ``(n, dim)`` -- one embedding per context item.
        importance_weights : np.ndarray
            Shape ``(n,)`` -- non-negative importance score per item.
        """
        # Normalise importance weights to a probability distribution
        w = importance_weights / (importance_weights.sum() + 1e-8)

        # Weighted mean
        mean = (w[:, None] * context_embeddings).sum(axis=0)

        # Centre the embeddings
        centered = context_embeddings - mean[None, :]

        # Apply sqrt-weights so that ordinary SVD == weighted SVD
        weighted = centered * np.sqrt(w[:, None])

        # Truncated SVD
        _U, S, Vt = np.linalg.svd(weighted, full_matrices=False)

        k = min(self.context_rank, len(S))

        self.basis = Vt[:k].T                          # (dim, k)
        self.weights = S[:k] ** 2
        self.weights = self.weights / (self.weights.max() + 1e-8)

        # Stash embeddings for coherence scoring
        self._context_embeddings = context_embeddings.copy()

    # ------------------------------------------------------------------
    # Query warping
    # ------------------------------------------------------------------

    def warp_query(self, query: np.ndarray, strength: float = 0.1) -> np.ndarray:
        """Warp *query* toward the principal context directions.

        q' = q + strength * Σ_k  w_k (q · v_k) v_k

        The result is L2-normalised before return.

        Parameters
        ----------
        query : np.ndarray
            Shape ``(dim,)``.
        strength : float
            Scaling factor for the curvature boost.

        Returns
        -------
        np.ndarray
            Warped, unit-normalised query vector of shape ``(dim,)``.
        """
        if self.basis is None:
            return query

        proj = self.basis.T @ query                     # (k,)
        boost = self.basis @ (self.weights * proj * strength)  # (dim,)
        warped = query + boost
        return warped / (np.linalg.norm(warped) + 1e-8)

    # ------------------------------------------------------------------
    # Coherence measurement
    # ------------------------------------------------------------------

    def coherence_score(self) -> float:
        """Average pairwise cosine similarity of stored context embeddings.

        Returns 0.0 when fewer than two embeddings are available.
        """
        if self._context_embeddings is None or self._context_embeddings.shape[0] < 2:
            return 0.0

        embeddings = self._context_embeddings
        # L2-normalise rows for cosine similarity via dot product
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        normed = embeddings / (norms + 1e-8)

        sims = normed @ normed.T                        # (n, n)

        # Upper triangle (excluding diagonal)
        n = sims.shape[0]
        iu = np.triu_indices(n, k=1)
        upper = sims[iu]

        if upper.size == 0:
            return 0.0

        return float(upper.mean())

    def should_warp(self, min_coherence: float = 0.3) -> bool:
        """Return True when context coherence exceeds *min_coherence*."""
        return self.coherence_score() > min_coherence

    # ------------------------------------------------------------------
    # Housekeeping
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Clear all computed state."""
        self.basis = None
        self.weights = None
        self._context_embeddings = None

    # ------------------------------------------------------------------
    # Inspection helpers
    # ------------------------------------------------------------------

    def get_principal_directions(
        self, top_n: int = 3
    ) -> list[tuple[np.ndarray, float]]:
        """Return the top-N (direction_vector, weight) pairs.

        Useful for visualisation and debugging.
        """
        if self.basis is None or self.weights is None:
            return []

        k = min(top_n, self.basis.shape[1])
        return [
            (self.basis[:, i].copy(), float(self.weights[i]))
            for i in range(k)
        ]
