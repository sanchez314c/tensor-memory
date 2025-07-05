"""
Tests for tensor_memory.compaction — ContextCompactor importance-threshold partitioning.
"""

import numpy as np
import pytest

from tensor_memory.compaction import ContextCompactor
from tensor_memory.types import CompactionResult


class TestShouldCompact:
    def test_should_compact_threshold(self):
        """should_compact should return True when tokens exceed threshold."""
        cc = ContextCompactor(max_tokens=100000, collapse_threshold=0.75)

        # 75000 < 75000 -> False (equal is not greater)
        assert cc.should_compact(74999) is False

        # 75001 > 75000 -> True
        assert cc.should_compact(75001) is True

        # Exactly at threshold: 75000 is not > 75000
        assert cc.should_compact(75000) is False

        # Way over
        assert cc.should_compact(100000) is True

    def test_should_compact_with_custom_values(self):
        """should_compact with different max_tokens and threshold."""
        cc = ContextCompactor(max_tokens=50000, collapse_threshold=0.5)
        assert cc.should_compact(25001) is True
        assert cc.should_compact(24999) is False


class TestCompact:
    def _make_messages(self, n: int) -> list[dict]:
        """Generate n test messages with varying content."""
        roles = ["user", "assistant", "system"]
        messages = []
        for i in range(n):
            messages.append({
                "id": f"msg_{i}",
                "role": roles[i % len(roles)],
                "content": f"This is message number {i} with some content about topic {i % 5}. "
                           f"It contains enough text to have reasonable token estimates.",
                "turn": i,
            })
        return messages

    def test_compact_partitions_by_importance(self):
        """compact should partition messages into core/horizon/archived by score."""
        cc = ContextCompactor(
            high_importance=0.6,
            low_importance=0.3,
        )

        messages = self._make_messages(10)
        # Scores: 5 high, 3 medium, 2 low
        scores = np.array([0.9, 0.8, 0.7, 0.65, 0.62, 0.5, 0.4, 0.35, 0.2, 0.1])

        result = cc.compact(messages, scores)

        # 5 high-importance messages should be in core
        assert len(result.core_messages) == 5
        # 2 low-importance messages should be archived
        assert len(result.archived_ids) == 2
        # 3 medium messages should produce some horizon summaries
        assert len(result.horizon_summaries) > 0
        assert result.original_count == 10
        assert result.retained_count == len(result.core_messages) + len(result.horizon_summaries)

    def test_compact_empty_messages(self):
        """compact with empty messages should return empty CompactionResult."""
        cc = ContextCompactor()
        result = cc.compact([], np.array([]))

        assert result.core_messages == []
        assert result.horizon_summaries == []
        assert result.archived_ids == []
        assert result.tokens_saved == 0
        assert result.original_count == 0
        assert result.retained_count == 0

    def test_compact_all_high_importance(self):
        """When all scores are high, everything should be in core_messages."""
        cc = ContextCompactor(high_importance=0.6)
        messages = self._make_messages(5)
        scores = np.array([0.9, 0.85, 0.8, 0.75, 0.7])

        result = cc.compact(messages, scores)

        assert len(result.core_messages) == 5
        assert len(result.archived_ids) == 0
        assert len(result.horizon_summaries) == 0

    def test_compact_all_low_importance(self):
        """When all scores are low, everything should be archived."""
        cc = ContextCompactor(low_importance=0.3)
        messages = self._make_messages(5)
        scores = np.array([0.1, 0.05, 0.2, 0.15, 0.25])

        result = cc.compact(messages, scores)

        assert len(result.core_messages) == 0
        assert len(result.archived_ids) == 5

    def test_compact_preserves_message_order(self):
        """Core messages should maintain their original ordering."""
        cc = ContextCompactor(high_importance=0.5)
        messages = [
            {"id": "a", "role": "user", "content": "first message here", "turn": 0},
            {"id": "b", "role": "user", "content": "second message here", "turn": 1},
            {"id": "c", "role": "user", "content": "third message here", "turn": 2},
        ]
        scores = np.array([0.8, 0.9, 0.7])

        result = cc.compact(messages, scores)

        assert len(result.core_messages) == 3
        assert result.core_messages[0]["id"] == "a"
        assert result.core_messages[1]["id"] == "b"
        assert result.core_messages[2]["id"] == "c"

    def test_compact_mismatched_lengths_raises(self):
        """compact should raise when messages and scores have different lengths."""
        cc = ContextCompactor()
        messages = self._make_messages(5)
        scores = np.array([0.5, 0.5, 0.5])

        with pytest.raises(ValueError):
            cc.compact(messages, scores)


class TestCompressionRatio:
    def test_compression_ratio(self):
        """compute_compression_ratio should reflect retained/original ratio."""
        cc = ContextCompactor()

        result = CompactionResult(
            original_count=20,
            retained_count=10,
        )
        ratio = cc.compute_compression_ratio(result)
        assert ratio == pytest.approx(0.5)

    def test_compression_ratio_no_compression(self):
        """If everything is retained, ratio should be 1.0."""
        cc = ContextCompactor()
        result = CompactionResult(original_count=10, retained_count=10)
        assert cc.compute_compression_ratio(result) == pytest.approx(1.0)

    def test_compression_ratio_empty(self):
        """If original_count is 0, ratio should be 1.0."""
        cc = ContextCompactor()
        result = CompactionResult(original_count=0, retained_count=0)
        assert cc.compute_compression_ratio(result) == pytest.approx(1.0)

    def test_compression_ratio_full_compression(self):
        """If nothing is retained, ratio should be 0.0."""
        cc = ContextCompactor()
        result = CompactionResult(original_count=10, retained_count=0)
        assert cc.compute_compression_ratio(result) == pytest.approx(0.0)

    def test_tokens_saved_positive(self):
        """compact should report positive tokens_saved when messages are compressed/archived."""
        cc = ContextCompactor(high_importance=0.6, low_importance=0.3)

        messages = []
        for i in range(20):
            messages.append({
                "id": f"msg_{i}",
                "role": "user",
                "content": f"Message {i} " * 50,  # ~300 chars each
                "turn": i,
            })

        # Mix of high, medium, low scores
        scores = np.linspace(0.1, 0.9, 20)
        result = cc.compact(messages, scores)

        assert result.tokens_saved > 0
