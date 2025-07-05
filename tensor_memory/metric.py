"""
Learned Metric Layer (g_μν) for Tenso-Metric.

Implements a learned Mahalanobis distance that evolves from contrastive
triplet feedback. The metric tensor is parameterized as M = I + L @ L^T
where L is a low-rank (dim x rank) matrix. This avoids ever materializing
the full (dim x dim) matrix.

Distance: d(x,y) = sqrt(||x-y||² + ||L^T(x-y)||²)
         which equals sqrt((x-y)^T (I + L L^T) (x-y))

Starting from L=0 gives standard Euclidean distance. As contrastive
feedback accumulates, L learns to warp the space so that semantically
similar items cluster tighter and dissimilar items spread apart.
"""

from __future__ import annotations

import os

import numpy as np


class MetricLayer:
    """Low-rank learned Mahalanobis metric with contrastive triplet updates."""

    def __init__(
        self,
        dim: int = 768,
        rank: int = 16,
        learning_rate: float = 0.01,
        max_rank: int = 32,
    ) -> None:
        self.dim = dim
        self.rank = rank
        self.learning_rate = learning_rate
        self.max_rank = max_rank

        # Low-rank factor: M = I + L @ L^T
        # Starts as zeros so initial metric is pure Euclidean.
        self.L = np.zeros((dim, rank), dtype=np.float32)

        # Training bookkeeping
        self.training_steps: int = 0
        self.cumulative_loss: float = 0.0

        # Triplet margin
        self._margin: float = 0.5

    # ------------------------------------------------------------------
    # Distance & similarity
    # ------------------------------------------------------------------

    def distance(self, a: np.ndarray, b: np.ndarray) -> float:
        """
        Mahalanobis distance under M = I + L L^T.

        d(a,b) = sqrt(||a-b||² + ||L^T (a-b)||²)

        Never forms the full dim x dim matrix. The projection L^T d
        is (rank,) which is cheap.
        """
        diff = (a - b).astype(np.float32)
        base = float(np.dot(diff, diff))
        proj = diff @ self.L  # (rank,)
        correction = float(np.dot(proj, proj))
        return float(np.sqrt(max(base + correction, 0.0)))

    def batch_distance(self, query: np.ndarray, candidates: np.ndarray) -> np.ndarray:
        """
        Vectorized distance from a single query to N candidates.

        Parameters
        ----------
        query : (dim,) array
        candidates : (N, dim) array

        Returns
        -------
        distances : (N,) array
        """
        diffs = (candidates - query[np.newaxis, :]).astype(np.float32)  # (N, dim)
        base = np.sum(diffs ** 2, axis=1)  # (N,)
        projections = diffs @ self.L  # (N, rank) -- cheap multiply
        correction = np.sum(projections ** 2, axis=1)  # (N,)
        return np.sqrt(np.maximum(base + correction, 0.0))

    def similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Inverse-distance similarity: 1 / (1 + d(a,b))."""
        return 1.0 / (1.0 + self.distance(a, b))

    def batch_similarity(self, query: np.ndarray, candidates: np.ndarray) -> np.ndarray:
        """Vectorized similarity scores for N candidates."""
        return 1.0 / (1.0 + self.batch_distance(query, candidates))

    # ------------------------------------------------------------------
    # Contrastive triplet learning
    # ------------------------------------------------------------------

    def update(
        self,
        anchor: np.ndarray,
        positive: np.ndarray,
        negative: np.ndarray,
    ) -> float:
        """
        Single contrastive triplet update on the low-rank factor L.

        Loss = max(0, d_pos - d_neg + margin)

        When loss > 0, we need dLoss/dL. The distance squared under
        M = I + L L^T is:

            d²(x,y) = ||x-y||² + ||L^T(x-y)||²

        Let d_p = diff_pos, d_n = diff_neg. Then:

            d(d²)/dL = 2 * L^T d  ⊗  d   (rank-1 outer product form)

        More precisely, d(d²(x,y))/dL = 2 * d_xy @ (L^T d_xy)^T
        where d_xy = (x - y) as a column vector.

        For the full loss gradient through the sqrt:
            dLoss/dL = (dd_pos/dL) - (dd_neg/dL)
        where dd/dL = (1 / (2*d)) * d(d²)/dL = (d_xy @ proj^T) / d

        We apply gradient descent: L -= lr * dLoss/dL

        Parameters
        ----------
        anchor, positive, negative : (dim,) arrays

        Returns
        -------
        loss : float (the triplet loss value)
        """
        anchor = anchor.astype(np.float32)
        positive = positive.astype(np.float32)
        negative = negative.astype(np.float32)

        diff_pos = anchor - positive  # (dim,)
        diff_neg = anchor - negative  # (dim,)

        # Compute distances
        d_pos = self._raw_distance(diff_pos)
        d_neg = self._raw_distance(diff_neg)

        loss = max(0.0, d_pos - d_neg + self._margin)

        if loss > 0.0:
            # Gradient of d(x,y) w.r.t. L:
            #   d(d²)/dL = 2 * diff @ (L^T diff)^T = 2 * diff @ proj^T
            # where proj = L^T @ diff (shape (rank,)), diff is (dim,)
            #
            # Through the sqrt: dd/dL = (diff @ proj^T) / d
            # This is a rank-1 outer product: (dim, 1) @ (1, rank) = (dim, rank)
            #
            # When L ≈ 0, proj ≈ 0 and the gradient vanishes (saddle point).
            # We break the saddle by seeding L with a small perturbation
            # along the contrastive direction when the gradient norm is
            # too small to make progress.

            proj_pos = diff_pos @ self.L  # (rank,)
            proj_neg = diff_neg @ self.L  # (rank,)

            eps = 1e-8

            if d_pos > eps:
                grad_pos = np.outer(diff_pos, proj_pos) / d_pos  # (dim, rank)
            else:
                grad_pos = np.zeros_like(self.L)

            if d_neg > eps:
                grad_neg = np.outer(diff_neg, proj_neg) / d_neg  # (dim, rank)
            else:
                grad_neg = np.zeros_like(self.L)

            # dLoss/dL = dd_pos/dL - dd_neg/dL
            grad = grad_pos - grad_neg  # (dim, rank)

            grad_norm = float(np.linalg.norm(grad))

            if grad_norm < eps:
                # Saddle point escape: seed L with an aggressive contrastive
                # perturbation across MULTIPLE columns. We want L to learn
                # directions where positive pairs project shorter than
                # negative pairs. Seeding multiple columns breaks symmetry
                # faster than a single column.
                norm_pos = diff_pos / (np.linalg.norm(diff_pos) + eps)
                norm_neg = diff_neg / (np.linalg.norm(diff_neg) + eps)
                # Contrastive direction: shrink positive, expand negative
                contrast = norm_pos - norm_neg  # (dim,)
                c_norm = np.linalg.norm(contrast) + eps
                contrast = contrast / c_norm
                # Seed multiple columns with scaled contrastive signal
                seed = np.zeros_like(self.L)
                n_cols = min(self.rank, 4)  # seed up to 4 columns
                for col_i in range(n_cols):
                    # Add small random perturbation per column for diversity
                    noise = np.random.randn(self.dim).astype(np.float32) * 0.1
                    seed[:, col_i] = self.learning_rate * 10 * (contrast + noise)
                self.L += seed
            else:
                # Standard gradient descent
                self.L -= self.learning_rate * grad

        self.training_steps += 1
        self.cumulative_loss += loss

        return loss

    def _raw_distance(self, diff: np.ndarray) -> float:
        """Compute distance from a pre-computed difference vector."""
        base = float(np.dot(diff, diff))
        proj = diff @ self.L
        correction = float(np.dot(proj, proj))
        return float(np.sqrt(max(base + correction, 0.0)))

    # ------------------------------------------------------------------
    # Rank compression via SVD
    # ------------------------------------------------------------------

    def compress(self) -> None:
        """
        Compress L via SVD, keeping only the top max_rank singular values.

        Only compresses if the effective rank (columns) of L exceeds max_rank.
        After compression, L has shape (dim, max_rank) containing the most
        significant learned directions.
        """
        current_rank = self.L.shape[1]
        if current_rank <= self.max_rank:
            return

        # SVD: L = U @ diag(s) @ Vt
        # We want the best rank-k approximation of L itself.
        # L_k = U[:, :k] @ diag(s[:k])
        # (We fold the singular values into U so L_k has shape (dim, k))
        U, s, _Vt = np.linalg.svd(self.L, full_matrices=False)
        k = self.max_rank
        self.L = (U[:, :k] * s[np.newaxis, :k]).astype(np.float32)
        self.rank = k

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        """Save the metric layer to disk."""
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)

        np.savez(
            path,
            L=self.L,
            dim=np.array(self.dim),
            rank=np.array(self.rank),
            max_rank=np.array(self.max_rank),
            learning_rate=np.array(self.learning_rate),
            training_steps=np.array(self.training_steps),
            cumulative_loss=np.array(self.cumulative_loss),
        )

    @classmethod
    def load(cls, path: str) -> MetricLayer:
        """Load a metric layer from disk."""
        # Accept path with or without .npz extension
        load_path = path if path.endswith(".npz") else path + ".npz"
        data = np.load(load_path)

        layer = cls(
            dim=int(data["dim"]),
            rank=int(data["rank"]),
            learning_rate=float(data["learning_rate"]),
            max_rank=int(data["max_rank"]),
        )
        layer.L = data["L"].astype(np.float32)
        layer.training_steps = int(data["training_steps"])
        layer.cumulative_loss = float(data["cumulative_loss"])
        return layer

    # ------------------------------------------------------------------
    # Properties & utilities
    # ------------------------------------------------------------------

    @property
    def training_loss(self) -> float:
        """Average training loss across all update steps."""
        return self.cumulative_loss / max(self.training_steps, 1)

    def reset(self) -> None:
        """Reset L to zeros, restoring pure Euclidean distance."""
        self.L = np.zeros((self.dim, self.rank), dtype=np.float32)
        self.training_steps = 0
        self.cumulative_loss = 0.0

    @property
    def is_euclidean(self) -> bool:
        """True if the metric is still pure Euclidean (L is all zeros)."""
        return not np.any(self.L)

    @property
    def effective_rank(self) -> int:
        """Number of significant singular values in L (threshold 1e-6)."""
        if self.is_euclidean:
            return 0
        s = np.linalg.svd(self.L, compute_uv=False)
        return int(np.sum(s > 1e-6))

    def __repr__(self) -> str:
        return (
            f"MetricLayer(dim={self.dim}, rank={self.rank}, "
            f"max_rank={self.max_rank}, steps={self.training_steps}, "
            f"avg_loss={self.training_loss:.4f}, "
            f"euclidean={self.is_euclidean})"
        )
