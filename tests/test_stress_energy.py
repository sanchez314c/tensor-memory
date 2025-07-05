"""
Tests for tensor_memory.stress_energy — StressEnergyLayer importance scoring.
"""

import numpy as np
import pytest

from tensor_memory.stress_energy import StressEnergyLayer


class TestRecencyDecay:
    def test_recency_decay(self):
        """Newer messages (lower age) should score higher than older messages."""
        se = StressEnergyLayer(recency_halflife=10)

        messages = [
            {"role": "user", "content": "old message with some words here", "turn": 0},
            {"role": "user", "content": "mid message with some words here", "turn": 10},
            {"role": "user", "content": "new message with some words here", "turn": 20},
        ]
        current_turn = 20

        scores = se.compute_importance(messages, current_turn)

        # Newest message (age=0) should score highest
        assert scores[2] > scores[1]
        assert scores[1] > scores[0]


class TestRoleWeights:
    def test_role_weights(self):
        """user messages should score higher than assistant, which scores higher than system."""
        se = StressEnergyLayer(recency_halflife=10)

        # All at the same turn so recency is equal
        messages = [
            {"role": "system", "content": "You are a helpful assistant with tools", "turn": 5},
            {"role": "assistant", "content": "I can help you with those tools today", "turn": 5},
            {"role": "user", "content": "Help me build something cool with tools", "turn": 5},
        ]
        current_turn = 5

        scores = se.compute_importance(messages, current_turn)

        # user (index 2) > assistant (index 1) > system (index 0)
        assert scores[2] > scores[1]
        assert scores[1] > scores[0]


class TestVacuumAndClassification:
    def test_identify_vacuum(self):
        """identify_vacuum should return indices of low-scoring messages."""
        se = StressEnergyLayer(recency_halflife=5)

        scores = np.array([0.05, 0.8, 0.02, 0.9, 0.01])
        vacuum_indices = se.identify_vacuum(scores, threshold=0.1)

        assert 0 in vacuum_indices
        assert 2 in vacuum_indices
        assert 4 in vacuum_indices
        assert 1 not in vacuum_indices
        assert 3 not in vacuum_indices

    def test_identify_vacuum_empty(self):
        """identify_vacuum with empty scores should return empty list."""
        se = StressEnergyLayer()
        result = se.identify_vacuum(np.array([]), threshold=0.1)
        assert result == []

    def test_classify_importance_categories(self):
        """classify_importance should bin into high/medium/low correctly."""
        se = StressEnergyLayer()

        scores = np.array([0.1, 0.4, 0.8, 0.2, 0.55, 0.95, 0.05, 0.35])

        classified = se.classify_importance(scores)

        assert "high" in classified
        assert "medium" in classified
        assert "low" in classified

        # High: >= 0.6 -> indices 2, 5 (values 0.8, 0.95)
        assert 2 in classified["high"]
        assert 5 in classified["high"]

        # Medium: >= 0.3 and < 0.6 -> indices 1, 4, 7 (values 0.4, 0.55, 0.35)
        assert 1 in classified["medium"]
        assert 4 in classified["medium"]
        assert 7 in classified["medium"]

        # Low: < 0.3 -> indices 0, 3, 6 (values 0.1, 0.2, 0.05)
        assert 0 in classified["low"]
        assert 3 in classified["low"]
        assert 6 in classified["low"]

    def test_classify_importance_empty(self):
        """classify_importance with empty scores should return empty lists."""
        se = StressEnergyLayer()
        result = se.classify_importance(np.array([]))
        assert result == {"high": [], "medium": [], "low": []}


class TestMemoryImportance:
    def test_memory_importance_basic(self):
        """compute_memory_importance should return a score based on multiple signals."""
        se = StressEnergyLayer(recency_halflife=10)

        # Recent, marker-containing, frequently-referenced memory
        score_high = se.compute_memory_importance(
            memory_text="This is a critical error that needs fixing immediately",
            memory_tags=["bug", "urgent"],
            age_turns=0,
            reference_count=5,
        )

        # Old, boring, never-referenced memory
        score_low = se.compute_memory_importance(
            memory_text="ok sure",
            memory_tags=[],
            age_turns=100,
            reference_count=0,
        )

        assert score_high > score_low

    def test_memory_importance_recency_matters(self):
        """Newer memories should score higher than older ones, all else being equal."""
        se = StressEnergyLayer(recency_halflife=10)
        text = "some test content with enough words to have density"
        tags = ["test"]

        recent = se.compute_memory_importance(text, tags, age_turns=0, reference_count=0)
        old = se.compute_memory_importance(text, tags, age_turns=50, reference_count=0)

        assert recent > old

    def test_memory_importance_references_matter(self):
        """More references should increase importance score."""
        se = StressEnergyLayer(recency_halflife=10)
        text = "referenced content with interesting facts about programming"
        tags = []

        no_refs = se.compute_memory_importance(text, tags, age_turns=5, reference_count=0)
        many_refs = se.compute_memory_importance(text, tags, age_turns=5, reference_count=10)

        assert many_refs > no_refs


class TestComputeImportanceEdgeCases:
    def test_empty_messages(self):
        """compute_importance with empty message list should return empty array."""
        se = StressEnergyLayer()
        scores = se.compute_importance([], current_turn=0)
        assert scores.shape == (0,)

    def test_single_message_normalized_to_one(self):
        """A single message should normalize to 1.0."""
        se = StressEnergyLayer()
        messages = [{"role": "user", "content": "hello world test", "turn": 0}]
        scores = se.compute_importance(messages, current_turn=0)
        assert len(scores) == 1
        assert scores[0] == pytest.approx(1.0)

    def test_marker_detection(self):
        """Messages with marker keywords should score higher."""
        se = StressEnergyLayer(recency_halflife=10)

        messages = [
            {"role": "user", "content": "everything is fine and working well today", "turn": 5},
            {"role": "user", "content": "there is a critical error in the system", "turn": 5},
        ]
        scores = se.compute_importance(messages, current_turn=5)

        # Message with "critical" and "error" markers should score higher
        assert scores[1] > scores[0]
