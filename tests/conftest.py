"""
Shared fixtures for the Tenso-Metric test suite.
"""

import numpy as np
import pytest

from tensor_memory.types import Memory
from tensor_memory.store import VectorStore
from tensor_memory.metric import MetricLayer
from tensor_memory.curvature import CurvatureLayer
from tensor_memory.lambda_layer import LambdaLayer


DIM = 768

TOPIC_WORDS = {
    "python": [
        "Python decorators and generators are powerful features",
        "asyncio event loop handles concurrent tasks in Python",
        "type hints improve Python code maintainability",
    ],
    "math": [
        "Linear algebra covers vector spaces and transformations",
        "Eigenvalues determine matrix behavior under multiplication",
        "The Jacobian matrix generalizes the derivative to multiple dimensions",
    ],
    "cooking": [
        "Maillard reaction creates browning on seared meats",
        "Emulsification stabilizes oil and water mixtures",
        "Fermentation converts sugars into acids and alcohols",
    ],
    "music": [
        "Counterpoint rules govern simultaneous melodic lines",
        "The circle of fifths maps key signature relationships",
        "Harmonic overtones define timbre of instruments",
    ],
}


def _make_unit_vector(dim: int, rng: np.random.Generator) -> np.ndarray:
    """Generate a random unit vector."""
    v = rng.standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)


@pytest.fixture
def rng():
    """Seeded random generator for reproducible tests."""
    return np.random.default_rng(42)


@pytest.fixture
def random_embedding(rng):
    """Factory fixture: returns a function that creates a random unit vector."""
    def _make(dim: int = DIM) -> np.ndarray:
        return _make_unit_vector(dim, rng)
    return _make


@pytest.fixture
def random_embeddings(rng):
    """Factory fixture: returns a function that creates n random unit vectors."""
    def _make(n: int, dim: int = DIM) -> np.ndarray:
        vecs = rng.standard_normal((n, dim)).astype(np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return vecs / norms
    return _make


@pytest.fixture
def sample_memories(rng):
    """Factory fixture: returns a function that creates n Memory objects with random embeddings."""
    def _make(n: int = 10, dim: int = DIM) -> list[Memory]:
        memories = []
        for i in range(n):
            emb = _make_unit_vector(dim, rng)
            mem = Memory(
                text=f"Sample memory number {i}",
                embedding=emb,
                importance=float(rng.uniform(0.1, 1.0)),
                source="user" if i % 2 == 0 else "assistant",
                tags=[f"tag_{i % 4}"],
            )
            memories.append(mem)
        return memories
    return _make


@pytest.fixture
def vector_store_with_data(rng):
    """VectorStore pre-loaded with 100 sample memories across 4 topics."""
    store = VectorStore(dim=DIM)

    topics = list(TOPIC_WORDS.keys())
    memories_per_topic = 25

    for topic_idx, topic in enumerate(topics):
        # Create a base direction for this topic so memories cluster
        base_dir = np.zeros(DIM, dtype=np.float32)
        base_dir[topic_idx * 10:(topic_idx + 1) * 10] = 1.0
        base_dir = base_dir / np.linalg.norm(base_dir)

        for j in range(memories_per_topic):
            # Perturb the base direction slightly
            noise = rng.standard_normal(DIM).astype(np.float32) * 0.3
            emb = base_dir + noise
            emb = emb / np.linalg.norm(emb)

            texts = TOPIC_WORDS[topic]
            text = texts[j % len(texts)]

            mem = Memory(
                text=f"[{topic}] {text} (variant {j})",
                embedding=emb,
                importance=float(rng.uniform(0.3, 1.0)),
                source="user",
                tags=[topic],
            )
            store.add(mem, emb)

    return store


@pytest.fixture
def metric_layer():
    """Fresh MetricLayer with default parameters."""
    return MetricLayer(dim=DIM, rank=16, learning_rate=0.01)


@pytest.fixture
def curvature_layer():
    """Fresh CurvatureLayer with default parameters."""
    return CurvatureLayer(dim=DIM, context_rank=16)


@pytest.fixture
def lambda_layer():
    """Fresh LambdaLayer with default parameters."""
    return LambdaLayer(dim=DIM, proj_rank=8)
