"""
Context Compaction — Gravitational collapse when context approaches capacity.

Importance-threshold partitioning:
  Active set:     high importance, kept verbatim in context
  Compressed set: medium importance, stored as cluster centroids + exemplars
  Archived set:   low importance, only findable via geodesic search

The analogy inverts: in physics, information loss at the event horizon is a PROBLEM.
In AI memory, controlled information loss IS THE GOAL of compaction.
"""

from __future__ import annotations

import re

import numpy as np

from tensor_memory.types import CompactionResult

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


class ContextCompactor:
    """Importance-threshold context partitioning (gravitational collapse)."""

    def __init__(
        self,
        max_tokens: int = 128000,
        collapse_threshold: float = 0.75,
        high_importance: float = 0.6,
        low_importance: float = 0.3,
        summary_max_sentences: int = 3,
    ):
        self.max_tokens = max_tokens
        self.collapse_threshold = collapse_threshold
        self.high_threshold = high_importance
        self.low_threshold = low_importance
        self.summary_max_sentences = summary_max_sentences

    def should_compact(self, current_tokens: int) -> bool:
        """Check if context has crossed the collapse threshold."""
        return current_tokens > self.max_tokens * self.collapse_threshold

    def compact(
        self,
        messages: list[dict],
        importance_scores: np.ndarray,
    ) -> CompactionResult:
        """
        Partition messages by importance and compress.

        Returns (core_messages, horizon_summaries, archived_ids, tokens_saved).

        Core: high-importance messages preserved verbatim.
        Horizon: compressed summaries with metadata preserved.
        Archived: low-importance messages removed from context.
        """
        if len(messages) == 0:
            return CompactionResult()

        if len(messages) != len(importance_scores):
            raise ValueError(
                f"Messages ({len(messages)}) and scores ({len(importance_scores)}) "
                "must have the same length"
            )

        core_messages: list[dict] = []
        medium_messages: list[dict] = []
        archived_ids: list[str] = []
        original_tokens = sum(self._estimate_tokens(m) for m in messages)

        for i, (msg, score) in enumerate(zip(messages, importance_scores)):
            if score >= self.high_threshold:
                core_messages.append(msg)
            elif score >= self.low_threshold:
                medium_messages.append(msg)
            else:
                msg_id = msg.get("id", f"msg_{i}")
                archived_ids.append(msg_id)

        # Compress medium-importance messages into summaries
        horizon_summaries = self._compress_medium(medium_messages)

        # Calculate token savings
        retained_tokens = sum(self._estimate_tokens(m) for m in core_messages)
        retained_tokens += sum(
            self._estimate_tokens(s) for s in horizon_summaries
        )
        tokens_saved = max(0, original_tokens - retained_tokens)

        return CompactionResult(
            core_messages=core_messages,
            horizon_summaries=horizon_summaries,
            archived_ids=archived_ids,
            tokens_saved=tokens_saved,
            original_count=len(messages),
            retained_count=len(core_messages) + len(horizon_summaries),
        )

    def _compress_medium(self, messages: list[dict]) -> list[dict]:
        """Compress medium-importance messages into cluster summaries."""
        if not messages:
            return []

        # Group by role for coherent summaries
        by_role: dict[str, list[dict]] = {}
        for msg in messages:
            role = msg.get("role", "unknown")
            by_role.setdefault(role, []).append(msg)

        summaries = []
        for role, msgs in by_role.items():
            if not msgs:
                continue

            # Chunk into groups of 5 for summarization
            for chunk_start in range(0, len(msgs), 5):
                chunk = msgs[chunk_start : chunk_start + 5]
                summary = self._summarize_chunk(chunk, role)
                summaries.append(summary)

        return summaries

    def _summarize_chunk(self, messages: list[dict], role: str) -> dict:
        """Create a summary of a chunk of messages."""
        contents = []
        for msg in messages:
            content = msg.get("content", "")
            # Extract key sentences (first and any with marker words)
            sentences = self._split_sentences(content)
            key_sentences = []

            if sentences:
                key_sentences.append(sentences[0])

            markers = {
                "error", "bug", "fix", "important", "critical",
                "solution", "result", "conclusion", "decided",
                "because", "therefore", "must", "should",
            }

            for s in sentences[1:]:
                lower = s.lower()
                if any(m in lower for m in markers):
                    key_sentences.append(s)
                    if len(key_sentences) >= self.summary_max_sentences:
                        break

            if key_sentences:
                contents.append(" ".join(key_sentences))

        combined = " | ".join(contents) if contents else "[compacted]"

        return {
            "role": role,
            "content": f"[COMPACTED {len(messages)} messages] {combined}",
            "compacted": True,
            "source_count": len(messages),
        }

    def _split_sentences(self, text: str) -> list[str]:
        """Split text into sentences on sentence-ending punctuation boundaries."""
        if not text:
            return []
        parts = _SENTENCE_RE.split(text.strip())
        return [p.strip() for p in parts if p.strip()]

    def _estimate_tokens(self, message: dict) -> int:
        """Rough token estimate: ~4 chars per token."""
        content = message.get("content", "")
        return max(1, len(content) // 4)

    def compute_compression_ratio(self, result: CompactionResult) -> float:
        """How much was compressed. 1.0 = no compression, 0.0 = everything removed."""
        if result.original_count == 0:
            return 1.0
        return result.retained_count / result.original_count
