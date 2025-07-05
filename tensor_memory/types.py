"""
Core data types for Tenso-Metric.

All the fundamental structures that flow through the retrieval pipeline.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Memory:
    """A single memory unit stored in the vector space."""

    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    text: str = ""
    embedding: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    importance: float = 0.5
    source: str = "user"
    tags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Serialize to dict (embedding excluded, stored separately)."""
        return {
            "id": self.id,
            "text": self.text,
            "metadata": self.metadata,
            "timestamp": self.timestamp,
            "importance": self.importance,
            "source": self.source,
            "tags": self.tags,
        }

    @classmethod
    def from_dict(cls, data: dict) -> Memory:
        return cls(
            id=data["id"],
            text=data["text"],
            metadata=data.get("metadata", {}),
            timestamp=data.get("timestamp", time.time()),
            importance=data.get("importance", 0.5),
            source=data.get("source", "user"),
            tags=data.get("tags", []),
        )


@dataclass
class RetrievalResult:
    """A single result from the retrieval pipeline with full score breakdown."""

    memory: Memory
    score: float
    breakdown: dict[str, float] = field(default_factory=lambda: {
        "base_similarity": 0.0,
        "metric_adjustment": 0.0,
        "curvature_boost": 0.0,
        "lambda_boost": 0.0,
        "importance_weight": 0.0,
    })
    hop_number: int = 0

    @property
    def final_score(self) -> float:
        return self.score


@dataclass
class Feedback:
    """Contrastive feedback signal for metric learning."""

    query_text: str
    query_embedding: np.ndarray | None = None
    good_ids: list[str] = field(default_factory=list)
    bad_ids: list[str] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)


@dataclass
class CompactionResult:
    """Result of context compaction (gravitational collapse)."""

    core_messages: list[dict[str, Any]] = field(default_factory=list)
    horizon_summaries: list[dict[str, Any]] = field(default_factory=list)
    archived_ids: list[str] = field(default_factory=list)
    tokens_saved: int = 0
    original_count: int = 0
    retained_count: int = 0


@dataclass
class EngineConfig:
    """Configuration for the TensoMetricEngine."""

    model: str = "nomic-embed-text"
    ollama_url: str = "http://localhost:11434"
    dim: int = 768
    metric_rank: int = 16
    metric_lr: float = 0.01
    curvature_rank: int = 16
    curvature_strength: float = 0.1
    curvature_coherence_gate: float = 0.3
    geodesic_max_hops: int = 3
    geodesic_beam_width: int = 5
    compaction_max_tokens: int = 128000
    compaction_threshold: float = 0.75
    recency_halflife: int = 10

    def to_dict(self) -> dict:
        return {
            "model": self.model,
            "ollama_url": self.ollama_url,
            "dim": self.dim,
            "metric_rank": self.metric_rank,
            "metric_lr": self.metric_lr,
            "curvature_rank": self.curvature_rank,
            "curvature_strength": self.curvature_strength,
            "curvature_coherence_gate": self.curvature_coherence_gate,
            "geodesic_max_hops": self.geodesic_max_hops,
            "geodesic_beam_width": self.geodesic_beam_width,
            "compaction_max_tokens": self.compaction_max_tokens,
            "compaction_threshold": self.compaction_threshold,
            "recency_halflife": self.recency_halflife,
        }

    @classmethod
    def from_dict(cls, data: dict) -> EngineConfig:
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})
