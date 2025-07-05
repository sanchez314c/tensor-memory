"""
Stress-Energy Layer (T_μν) for Tenso-Metric.

Multi-signal importance scoring that determines how much each message
or memory "warps" the retrieval geometry. Combines recency decay,
role authority, semantic density, explicit markers, and length into
a single importance tensor used downstream by compaction and retrieval.
"""

from __future__ import annotations

import math
import re

import numpy as np

# ln(2) — used for exponential half-life decay
_LN2 = 0.693


class StressEnergyLayer:
    """Multi-signal importance scorer for conversation messages and memories."""

    def __init__(self, recency_halflife: int = 10) -> None:
        self.recency_halflife = recency_halflife

        self.role_weights: dict[str, float] = {
            "user": 1.0,
            "assistant": 0.7,
            "system": 0.3,
        }

        self.marker_keywords: list[str] = [
            "error",
            "bug",
            "critical",
            "important",
            "fix",
            "broken",
            "fail",
            "urgent",
        ]

        # Pre-compile a single regex for marker detection.
        # Matches any keyword (case-insensitive) OR a question mark anywhere.
        _escaped = [re.escape(kw) for kw in self.marker_keywords]
        self._marker_re = re.compile(
            r"(?:" + "|".join(_escaped) + r"|\?)", re.IGNORECASE
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def compute_importance(
        self, messages: list[dict], current_turn: int
    ) -> np.ndarray:
        """Score every message in a conversation window.

        Parameters
        ----------
        messages : list[dict]
            Each dict must contain ``"role"`` (str), ``"content"`` (str),
            and ``"turn"`` (int).
        current_turn : int
            The current conversation turn number used to compute age.

        Returns
        -------
        np.ndarray
            Shape ``(N,)`` with importance scores normalized to ``[0, 1]``.
        """
        n = len(messages)
        if n == 0:
            return np.array([], dtype=np.float64)

        scores = np.empty(n, dtype=np.float64)

        for i, msg in enumerate(messages):
            role = msg.get("role", "user")
            content = msg.get("content", "")
            turn = msg.get("turn", 0)

            age = max(current_turn - turn, 0)

            # 1. Recency — exponential half-life decay, already in [0, 1]
            recency = math.exp(-_LN2 * age / max(self.recency_halflife, 1))

            # 2. Role weight — normalize to [0, 1] (max possible is 1.0)
            role_score = self.role_weights.get(role, 0.5)

            # 3. Semantic density — unique-word ratio
            density = self._semantic_density(content)

            # 4. Explicit markers — binary signal
            markers = 1.0 if self._has_markers(content) else 0.0

            # 5. Length signal — capped linear ramp
            length_signal = min(len(content) / 500.0, 1.0)

            # Weighted combination
            combined = (
                0.35 * recency
                + 0.20 * role_score
                + 0.20 * density
                + 0.15 * markers
                + 0.10 * length_signal
            )
            scores[i] = combined

        # Normalize to [0, 1] by dividing by the max score
        max_score = scores.max()
        if max_score > 0.0:
            scores /= max_score

        return scores

    def compute_memory_importance(
        self,
        memory_text: str,
        memory_tags: list[str],
        age_turns: int = 0,
        reference_count: int = 0,
    ) -> float:
        """Score a single memory for store-level ranking.

        Parameters
        ----------
        memory_text : str
            The text content of the memory.
        memory_tags : list[str]
            Tags attached to the memory (checked for marker keywords).
        age_turns : int
            How many turns ago the memory was created/updated.
        reference_count : int
            How many times the memory has been referenced.

        Returns
        -------
        float
            Importance score (not necessarily bounded to [0, 1] but
            typically falls within that range given the weight sum of 1.0).
        """
        # Recency decay
        recency = math.exp(
            -_LN2 * age_turns / max(self.recency_halflife, 1)
        )

        # Semantic density of memory text
        density = self._semantic_density(memory_text)

        # Marker presence — check both text and tags
        tag_blob = " ".join(memory_tags) if memory_tags else ""
        combined_text = memory_text + " " + tag_blob
        has_markers = 1.0 if self._has_markers(combined_text) else 0.0

        # Reference boost — capped linear ramp
        ref_boost = min(reference_count / 5.0, 1.0)

        return (
            0.30 * recency
            + 0.25 * density
            + 0.20 * has_markers
            + 0.25 * ref_boost
        )

    def identify_vacuum(
        self, scores: np.ndarray, threshold: float = 0.1
    ) -> list[int]:
        """Return indices of messages below *threshold* — compaction candidates.

        In GR terms these are regions of low stress-energy: informational
        vacuum that can be safely collapsed without losing curvature.

        Parameters
        ----------
        scores : np.ndarray
            Importance scores (output of :meth:`compute_importance`).
        threshold : float
            Scores strictly below this value are flagged.

        Returns
        -------
        list[int]
            Sorted indices of low-importance messages.
        """
        if scores.size == 0:
            return []
        indices: np.ndarray = np.where(scores < threshold)[0]
        return indices.tolist()

    def classify_importance(
        self, scores: np.ndarray
    ) -> dict[str, list[int]]:
        """Bin message indices into high / medium / low importance tiers.

        Parameters
        ----------
        scores : np.ndarray
            Importance scores (output of :meth:`compute_importance`).

        Returns
        -------
        dict[str, list[int]]
            Keys ``"high"``, ``"medium"``, ``"low"`` mapping to lists of
            message indices.
        """
        if scores.size == 0:
            return {"high": [], "medium": [], "low": []}

        high = np.where(scores >= 0.6)[0].tolist()
        medium = np.where((scores >= 0.3) & (scores < 0.6))[0].tolist()
        low = np.where(scores < 0.3)[0].tolist()

        return {"high": high, "medium": medium, "low": low}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _semantic_density(self, text: str) -> float:
        """Unique-word ratio as a proxy for information density."""
        words = text.lower().split()
        total = len(words)
        if total == 0:
            return 0.0
        return len(set(words)) / total

    def _has_markers(self, text: str) -> bool:
        """Check whether *text* contains any marker keyword or '?'."""
        return self._marker_re.search(text) is not None
