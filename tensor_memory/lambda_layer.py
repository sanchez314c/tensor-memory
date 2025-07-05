"""
Lambda Layer (Lg_uv) -- Persistent knowledge encoded INTO retrieval geometry.

This is the novel contribution. Rules, skills, and categorical preferences are
not prepended as context tokens. They live as geometric deformations of the
embedding space itself:

    1. Concept Anchors  -- Gaussian attractors that boost memories near a rule
    2. Category Biases  -- per-tag score multipliers
    3. Query Projection -- low-rank I + UV^T rotation that steers queries

Together these three mechanisms let the system "know" things without spending
a single context token on them.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


class LambdaLayer:
    """Persistent knowledge encoded as retrieval geometry bias.

    Args:
        dim: Embedding dimensionality (must match the vector store).
        proj_rank: Maximum rank of the query projection matrix.
    """

    def __init__(self, dim: int = 768, proj_rank: int = 8) -> None:
        self.dim = dim
        self.proj_rank = proj_rank

        # -- Concept Anchors --------------------------------------------------
        self.anchors: list[dict[str, Any]] = []

        # -- Category Biases ---------------------------------------------------
        self.category_biases: dict[str, float] = {}

        # -- Query Projection (I + UV^T) --------------------------------------
        self.proj_U: np.ndarray | None = None  # (dim, proj_rank)
        self.proj_V: np.ndarray | None = None  # (dim, proj_rank)
        self._proj_col: int = 0  # next free column for rank-1 updates

    # ======================================================================
    # 1. Concept Anchors -- Gaussian attractors in embedding space
    # ======================================================================

    def encode_rule(
        self,
        rule_text: str,
        embedding: np.ndarray,
        boost: float = 0.15,
        radius: float = 0.3,
    ) -> None:
        """Encode a rule as a Gaussian attractor.

        The rule text is stored only as a human-readable label. The actual
        knowledge lives in the center embedding and its geometric parameters.
        The rule is not in context. It is in the geometry.

        Args:
            rule_text: Human description of the rule (used as label).
            embedding: Unit-norm embedding that represents the rule concept.
            boost: Peak score boost when a memory sits exactly at center.
            radius: Standard deviation of the Gaussian (in embedding distance).
        """
        center = np.asarray(embedding, dtype=np.float32).ravel()
        if center.shape[0] != self.dim:
            raise ValueError(
                f"Anchor embedding dim {center.shape[0]} != layer dim {self.dim}"
            )
        # Normalize center to unit vector for consistent distance calculations
        norm = np.linalg.norm(center)
        if norm > 0:
            center = center / norm

        self.anchors.append({
            "center": center,
            "radius": float(radius),
            "boost": float(boost),
            "label": rule_text,
            "decay": "gaussian",
        })

    def compute_anchor_boost(self, memory_embedding: np.ndarray) -> float:
        """Compute total anchor boost for a memory embedding.

        Each anchor contributes: boost * exp(-||e - center||^2 / (2 * radius^2))

        Args:
            memory_embedding: Unit-norm embedding of the candidate memory.

        Returns:
            Total additive boost from all concept anchors.
        """
        if not self.anchors:
            return 0.0

        e = np.asarray(memory_embedding, dtype=np.float32).ravel()
        total = 0.0
        for anchor in self.anchors:
            center = anchor["center"]
            radius = anchor["radius"]
            boost = anchor["boost"]
            dist_sq = float(np.sum((e - center) ** 2))
            total += boost * np.exp(-dist_sq / (2.0 * radius * radius))
        return float(total)

    def remove_anchor(self, label: str) -> bool:
        """Remove all anchors matching the given label.

        Args:
            label: Label string to match.

        Returns:
            True if at least one anchor was removed.
        """
        before = len(self.anchors)
        self.anchors = [a for a in self.anchors if a["label"] != label]
        return len(self.anchors) < before

    # ======================================================================
    # 2. Category Biases -- per-category score multipliers
    # ======================================================================

    def set_category_bias(self, category: str, bias: float) -> None:
        """Set an additive score bias for a category tag.

        Args:
            category: Tag string (e.g. "code", "personal", "work").
            bias: Additive score boost when a memory carries this tag.
        """
        self.category_biases[category] = float(bias)

    def get_category_bias(self, category: str) -> float:
        """Return the bias for a category, defaulting to 0.0."""
        return self.category_biases.get(category, 0.0)

    def compute_category_boost(self, tags: list[str]) -> float:
        """Sum biases for all matching tags.

        Args:
            tags: List of category tags on a candidate memory.

        Returns:
            Total additive boost from category biases.
        """
        total = 0.0
        for tag in tags:
            total += self.category_biases.get(tag, 0.0)
        return total

    # ======================================================================
    # 3. Query Projection -- I + UV^T low-rank rotation
    # ======================================================================

    def encode_skill(
        self,
        skill_embedding: np.ndarray,
        keyword_embeddings: np.ndarray,
        strength: float = 0.02,
    ) -> None:
        """Encode a skill as a rank-1 update to the query projection.

        The projection matrix is I + U @ V^T. Each skill adds one column to
        U and V, rotating queries that align with the keyword direction toward
        the skill embedding.

        Args:
            skill_embedding: Embedding of the skill concept.
            keyword_embeddings: 2-D array of keyword embeddings (n_keywords, dim).
                Their mean defines the "trigger direction".
            strength: Scaling factor for this rank-1 update.
        """
        skill = np.asarray(skill_embedding, dtype=np.float32).ravel()
        keywords = np.asarray(keyword_embeddings, dtype=np.float32)
        if keywords.ndim == 1:
            keywords = keywords.reshape(1, -1)

        if skill.shape[0] != self.dim or keywords.shape[1] != self.dim:
            raise ValueError(
                f"Skill/keyword dim mismatch: skill={skill.shape[0]}, "
                f"keywords={keywords.shape[1]}, expected={self.dim}"
            )

        # Direction = mean of keyword embeddings, normalized
        direction = keywords.mean(axis=0)
        dir_norm = np.linalg.norm(direction)
        if dir_norm > 0:
            direction = direction / dir_norm

        # Normalize skill embedding
        skill_norm = np.linalg.norm(skill)
        if skill_norm > 0:
            skill = skill / skill_norm

        # Initialize U, V on first call
        if self.proj_U is None or self.proj_V is None:
            self.proj_U = np.zeros((self.dim, self.proj_rank), dtype=np.float32)
            self.proj_V = np.zeros((self.dim, self.proj_rank), dtype=np.float32)
            self._proj_col = 0

        # If we've filled all columns, expand capacity by doubling rank
        if self._proj_col >= self.proj_U.shape[1]:
            new_rank = self.proj_U.shape[1] * 2
            new_U = np.zeros((self.dim, new_rank), dtype=np.float32)
            new_V = np.zeros((self.dim, new_rank), dtype=np.float32)
            new_U[:, :self.proj_U.shape[1]] = self.proj_U
            new_V[:, :self.proj_V.shape[1]] = self.proj_V
            self.proj_U = new_U
            self.proj_V = new_V
            self.proj_rank = new_rank

        # Rank-1 update: U[:, col] = strength * skill, V[:, col] = strength * direction
        col = self._proj_col
        self.proj_U[:, col] = strength * skill
        self.proj_V[:, col] = strength * direction
        self._proj_col += 1

    def transform_query(self, query: np.ndarray) -> np.ndarray:
        """Apply the I + UV^T projection to a query vector.

        q' = q + U @ (V^T @ q), then re-normalize to unit length.

        Args:
            query: Unit-norm query embedding (1-D).

        Returns:
            Transformed unit-norm query embedding.
        """
        q = np.asarray(query, dtype=np.float32).ravel()

        if self.proj_U is None or self.proj_V is None:
            return q

        # Only use the filled columns
        U = self.proj_U[:, :self._proj_col]
        V = self.proj_V[:, :self._proj_col]

        # q' = q + U @ (V^T @ q)
        projection = V.T @ q        # (active_cols,)
        delta = U @ projection       # (dim,)
        q_prime = q + delta

        # Re-normalize to unit vector
        norm = np.linalg.norm(q_prime)
        if norm > 0:
            q_prime = q_prime / norm

        return q_prime

    # ======================================================================
    # Combined application
    # ======================================================================

    def apply_all(
        self,
        query: np.ndarray,
        memory_embedding: np.ndarray,
        memory_tags: list[str],
    ) -> tuple[np.ndarray, float]:
        """Apply all three lambda mechanisms.

        1. Transform the query via the I + UV^T projection.
        2. Compute anchor boost for the memory embedding.
        3. Compute category boost from the memory's tags.

        Args:
            query: Raw query embedding (1-D, unit-norm).
            memory_embedding: Candidate memory embedding (1-D, unit-norm).
            memory_tags: List of category tags on the candidate memory.

        Returns:
            Tuple of (transformed_query, total_boost) where total_boost is
            the sum of anchor and category boosts.
        """
        transformed_query = self.transform_query(query)
        anchor_boost = self.compute_anchor_boost(memory_embedding)
        category_boost = self.compute_category_boost(memory_tags)
        total_boost = anchor_boost + category_boost
        return transformed_query, total_boost

    # ======================================================================
    # Persistence
    # ======================================================================

    def save(self, path: str) -> None:
        """Serialize the lambda layer to disk.

        Creates two files:
            <path>.npz  -- numpy arrays (U, V, anchor centers)
            <path>.json -- anchors metadata, category biases, config
        """
        directory = Path(path).parent
        directory.mkdir(parents=True, exist_ok=True)

        # Build arrays dict for npz
        arrays: dict[str, np.ndarray] = {}
        if self.proj_U is not None:
            arrays["proj_U"] = self.proj_U[:, :self._proj_col]
        if self.proj_V is not None:
            arrays["proj_V"] = self.proj_V[:, :self._proj_col]

        # Store anchor centers as a stacked array for efficiency
        if self.anchors:
            centers = np.stack([a["center"] for a in self.anchors])
            arrays["anchor_centers"] = centers

        if arrays:
            np.savez(f"{path}.npz", **arrays)
        else:
            # Remove stale npz if it exists
            npz_path = Path(f"{path}.npz")
            if npz_path.exists():
                npz_path.unlink()

        # JSON metadata: anchors (without numpy centers), biases, config
        anchors_meta = []
        for a in self.anchors:
            anchors_meta.append({
                "center": a["center"].tolist(),
                "radius": a["radius"],
                "boost": a["boost"],
                "label": a["label"],
                "decay": a["decay"],
            })

        meta = {
            "dim": self.dim,
            "proj_rank": self.proj_rank,
            "proj_col": self._proj_col,
            "anchors": anchors_meta,
            "category_biases": self.category_biases,
        }
        with open(f"{path}.json", "w") as f:
            json.dump(meta, f, indent=2)

    @classmethod
    def load(cls, path: str) -> LambdaLayer:
        """Deserialize a lambda layer from disk.

        Args:
            path: Base path (without extension). Expects <path>.json and
                optionally <path>.npz.

        Returns:
            Restored LambdaLayer instance.
        """
        with open(f"{path}.json") as f:
            meta = json.load(f)

        dim = meta.get("dim", 768)
        proj_rank = meta.get("proj_rank", 8)
        layer = cls(dim=dim, proj_rank=proj_rank)

        # Restore category biases
        layer.category_biases = meta.get("category_biases", {})

        # Restore anchors
        for a in meta.get("anchors", []):
            layer.anchors.append({
                "center": np.asarray(a["center"], dtype=np.float32),
                "radius": float(a["radius"]),
                "boost": float(a["boost"]),
                "label": a["label"],
                "decay": a.get("decay", "gaussian"),
            })

        # Restore projection matrices from npz
        npz_path = Path(f"{path}.npz")
        if npz_path.exists():
            data = np.load(str(npz_path))
            proj_col = meta.get("proj_col", 0)

            if "proj_U" in data and "proj_V" in data:
                loaded_U = data["proj_U"].astype(np.float32)
                loaded_V = data["proj_V"].astype(np.float32)
                active_cols = loaded_U.shape[1]

                # Allocate full-rank buffers and fill
                effective_rank = max(proj_rank, active_cols)
                layer.proj_U = np.zeros((dim, effective_rank), dtype=np.float32)
                layer.proj_V = np.zeros((dim, effective_rank), dtype=np.float32)
                layer.proj_U[:, :active_cols] = loaded_U
                layer.proj_V[:, :active_cols] = loaded_V
                layer._proj_col = proj_col
                layer.proj_rank = effective_rank

        return layer

    # ======================================================================
    # Diagnostics
    # ======================================================================

    def stats(self) -> dict[str, Any]:
        """Return a summary of the current lambda layer state.

        Returns:
            Dict with anchor_count, category_count, projection_rank, and
            active_projections.
        """
        return {
            "anchor_count": len(self.anchors),
            "category_count": len(self.category_biases),
            "projection_rank": self.proj_rank,
            "active_projections": self._proj_col,
            "dim": self.dim,
        }

    def __repr__(self) -> str:
        s = self.stats()
        return (
            f"LambdaLayer(dim={s['dim']}, anchors={s['anchor_count']}, "
            f"categories={s['category_count']}, "
            f"projections={s['active_projections']}/{s['projection_rank']})"
        )
