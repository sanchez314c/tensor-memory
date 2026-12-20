"""
Tests for tensor_memory.types — Memory, EngineConfig, and related data structures.
"""

import time

import numpy as np

from tensor_memory.types import EngineConfig, Memory


class TestMemory:
    def test_memory_creation_defaults(self):
        """Memory should populate defaults for id, timestamp, importance, source, etc."""
        mem = Memory(text="hello world")

        assert mem.text == "hello world"
        assert isinstance(mem.id, str)
        assert len(mem.id) == 12
        assert mem.embedding is None
        assert mem.metadata == {}
        assert mem.importance == 0.5
        assert mem.source == "user"
        assert mem.tags == []
        # Timestamp should be recent (within 5 seconds)
        assert abs(mem.timestamp - time.time()) < 5.0

    def test_memory_unique_ids(self):
        """Each Memory instance should get a unique ID."""
        ids = {Memory(text=f"mem {i}").id for i in range(100)}
        assert len(ids) == 100

    def test_memory_serialization_roundtrip(self):
        """to_dict -> from_dict should preserve all fields except embedding."""
        original = Memory(
            text="roundtrip test",
            metadata={"key": "value", "nested": {"a": 1}},
            importance=0.9,
            source="assistant",
            tags=["code", "python"],
        )

        data = original.to_dict()
        restored = Memory.from_dict(data)

        assert restored.id == original.id
        assert restored.text == original.text
        assert restored.metadata == original.metadata
        assert restored.importance == original.importance
        assert restored.source == original.source
        assert restored.tags == original.tags
        assert abs(restored.timestamp - original.timestamp) < 0.001

    def test_memory_serialization_excludes_embedding(self):
        """to_dict should not include the embedding field."""
        emb = np.random.randn(768).astype(np.float32)
        mem = Memory(text="has embedding", embedding=emb)
        data = mem.to_dict()
        assert "embedding" not in data

    def test_memory_from_dict_with_missing_optional_fields(self):
        """from_dict should handle missing optional fields gracefully."""
        minimal = {"id": "abc123", "text": "minimal"}
        mem = Memory.from_dict(minimal)
        assert mem.id == "abc123"
        assert mem.text == "minimal"
        assert mem.source == "user"
        assert mem.importance == 0.5
        assert mem.tags == []


class TestEngineConfig:
    def test_engine_config_defaults(self):
        """EngineConfig should have sensible defaults."""
        cfg = EngineConfig()

        assert cfg.model == "nomic-embed-text"
        assert cfg.ollama_url == "http://localhost:11434"
        assert cfg.dim == 768
        assert cfg.metric_rank == 16
        assert cfg.metric_lr == 0.01
        assert cfg.curvature_rank == 16
        assert cfg.curvature_strength == 0.1
        assert cfg.curvature_coherence_gate == 0.3
        assert cfg.geodesic_max_hops == 3
        assert cfg.geodesic_beam_width == 5
        assert cfg.compaction_max_tokens == 128000
        assert cfg.compaction_threshold == 0.75
        assert cfg.recency_halflife == 10

    def test_engine_config_from_dict(self):
        """from_dict should construct config from a dict, ignoring unknown keys."""
        data = {
            "model": "custom-model",
            "dim": 512,
            "metric_rank": 32,
            "unknown_key": "should_be_ignored",
            "another_unknown": 999,
        }
        cfg = EngineConfig.from_dict(data)

        assert cfg.model == "custom-model"
        assert cfg.dim == 512
        assert cfg.metric_rank == 32
        # Defaults remain for unspecified fields
        assert cfg.metric_lr == 0.01
        assert cfg.geodesic_max_hops == 3

    def test_engine_config_roundtrip(self):
        """to_dict -> from_dict should preserve all values."""
        original = EngineConfig(
            model="test-model",
            dim=512,
            metric_lr=0.05,
            geodesic_max_hops=5,
        )
        data = original.to_dict()
        restored = EngineConfig.from_dict(data)

        assert restored.model == original.model
        assert restored.dim == original.dim
        assert restored.metric_lr == original.metric_lr
        assert restored.geodesic_max_hops == original.geodesic_max_hops
        assert restored.compaction_max_tokens == original.compaction_max_tokens
