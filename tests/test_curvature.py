"""
Tests for tensor_memory.curvature — CurvatureLayer context-aware query warping.
"""

import numpy as np
import pytest

from tensor_memory.curvature import CurvatureLayer


DIM = 768


class TestCurvatureWarp:
    def test_warp_returns_unit_vector(self, random_embedding, random_embeddings):
        """warp_query should always return a unit-norm vector."""
        cl = CurvatureLayer(dim=DIM, context_rank=16)
        ctx_embs = random_embeddings(10)
        weights = np.ones(10, dtype=np.float32)
        cl.compute_from_context(ctx_embs, weights)

        query = random_embedding()
        warped = cl.warp_query(query, strength=0.5)

        norm = np.linalg.norm(warped)
        np.testing.assert_allclose(norm, 1.0, atol=1e-5)

    def test_no_warp_when_no_context(self, random_embedding):
        """warp_query should return the original query when no context is set."""
        cl = CurvatureLayer(dim=DIM, context_rank=16)
        query = random_embedding()

        warped = cl.warp_query(query, strength=0.5)

        np.testing.assert_array_equal(warped, query)

    def test_warp_amplifies_context_direction(self, random_embeddings):
        """Warped query should be more aligned with context principal direction."""
        rng = np.random.default_rng(321)
        cl = CurvatureLayer(dim=DIM, context_rank=16)

        # Create context that's clustered around a specific direction
        base_dir = np.zeros(DIM, dtype=np.float32)
        base_dir[:10] = 1.0
        base_dir = base_dir / np.linalg.norm(base_dir)

        # Generate context embeddings biased toward base_dir
        n_ctx = 20
        ctx_embs = np.zeros((n_ctx, DIM), dtype=np.float32)
        for i in range(n_ctx):
            noise = rng.standard_normal(DIM).astype(np.float32) * 0.1
            ctx_embs[i] = base_dir + noise
            ctx_embs[i] /= np.linalg.norm(ctx_embs[i])

        weights = np.ones(n_ctx, dtype=np.float32)
        cl.compute_from_context(ctx_embs, weights)

        # Query is random — low alignment with context direction
        query = rng.standard_normal(DIM).astype(np.float32)
        query = query / np.linalg.norm(query)

        # Use moderate strength
        warped = cl.warp_query(query, strength=0.3)

        # Warped query should have different alignment with the principal
        # direction of the context. Since context is clustered around base_dir,
        # curvature should push the query toward that direction.
        # We test that warping actually changes the query meaningfully.
        diff = np.linalg.norm(warped - query)
        assert diff > 1e-4, (
            f"Warp should change the query vector (diff={diff:.6f})"
        )

        # Project both onto context principal direction
        orig_proj = abs(float(np.dot(query, base_dir)))
        warped_proj = abs(float(np.dot(warped, base_dir)))

        # The warped query should have stronger projection onto context direction
        assert warped_proj > orig_proj, (
            f"Expected warped projection ({warped_proj:.4f}) > "
            f"original ({orig_proj:.4f}) onto context direction"
        )


class TestCurvatureContext:
    def test_compute_from_context_sets_basis(self, random_embeddings):
        """compute_from_context should populate basis and weights."""
        cl = CurvatureLayer(dim=DIM, context_rank=8)

        assert cl.basis is None
        assert cl.weights is None

        ctx_embs = random_embeddings(15)
        weights = np.random.default_rng(11).uniform(0.1, 1.0, 15).astype(np.float32)

        cl.compute_from_context(ctx_embs, weights)

        assert cl.basis is not None
        assert cl.weights is not None
        assert cl.basis.shape[0] == DIM
        assert cl.basis.shape[1] <= 8
        assert cl.weights.shape[0] == cl.basis.shape[1]

    def test_reset_clears_state(self, random_embeddings):
        """reset should clear basis, weights, and context embeddings."""
        cl = CurvatureLayer(dim=DIM, context_rank=8)
        ctx_embs = random_embeddings(5)
        cl.compute_from_context(ctx_embs, np.ones(5))

        assert cl.basis is not None

        cl.reset()

        assert cl.basis is None
        assert cl.weights is None
        assert cl._context_embeddings is None


class TestCurvatureCoherence:
    def test_coherence_score_range(self, random_embeddings):
        """coherence_score should return a value in [0, 1] (approximately)."""
        cl = CurvatureLayer(dim=DIM, context_rank=8)
        ctx_embs = random_embeddings(20)
        cl.compute_from_context(ctx_embs, np.ones(20))

        score = cl.coherence_score()

        # With random high-dimensional vectors, coherence should be near 0
        # but technically could be slightly negative due to random orthogonality.
        # We just verify it's a reasonable float.
        assert isinstance(score, float)
        assert -0.5 <= score <= 1.0

    def test_coherence_score_high_for_similar_vectors(self):
        """Highly similar context embeddings should produce high coherence."""
        cl = CurvatureLayer(dim=DIM, context_rank=8)
        rng = np.random.default_rng(44)

        # All context vectors nearly identical
        base = rng.standard_normal(DIM).astype(np.float32)
        base = base / np.linalg.norm(base)

        ctx_embs = np.tile(base, (10, 1))
        # Add tiny noise
        ctx_embs += rng.standard_normal((10, DIM)).astype(np.float32) * 0.001
        norms = np.linalg.norm(ctx_embs, axis=1, keepdims=True)
        ctx_embs /= norms

        cl.compute_from_context(ctx_embs, np.ones(10))
        score = cl.coherence_score()

        assert score > 0.9

    def test_coherence_zero_with_no_context(self):
        """coherence_score should return 0.0 with no context."""
        cl = CurvatureLayer(dim=DIM, context_rank=8)
        assert cl.coherence_score() == 0.0

    def test_coherence_zero_with_single_embedding(self):
        """coherence_score should return 0.0 with only one embedding."""
        cl = CurvatureLayer(dim=DIM, context_rank=8)
        rng = np.random.default_rng(55)
        emb = rng.standard_normal((1, DIM)).astype(np.float32)
        cl.compute_from_context(emb, np.array([1.0]))
        assert cl.coherence_score() == 0.0


class TestCurvatureGate:
    def test_should_warp_gate(self):
        """should_warp should respect the min_coherence threshold."""
        cl = CurvatureLayer(dim=DIM, context_rank=8)
        rng = np.random.default_rng(66)

        # High coherence context: nearly identical vectors
        base = rng.standard_normal(DIM).astype(np.float32)
        base = base / np.linalg.norm(base)
        ctx_embs = np.tile(base, (10, 1))
        ctx_embs += rng.standard_normal((10, DIM)).astype(np.float32) * 0.001
        norms = np.linalg.norm(ctx_embs, axis=1, keepdims=True)
        ctx_embs /= norms

        cl.compute_from_context(ctx_embs, np.ones(10))

        # With high coherence, should_warp(0.3) should be True
        assert cl.should_warp(min_coherence=0.3) is True

        # With threshold above possible coherence
        assert cl.should_warp(min_coherence=1.1) is False

    def test_should_warp_false_with_random_context(self, random_embeddings):
        """Random context should have low coherence, so should_warp should be False."""
        cl = CurvatureLayer(dim=DIM, context_rank=8)
        ctx_embs = random_embeddings(20)
        cl.compute_from_context(ctx_embs, np.ones(20))

        # Random 768-dim vectors have near-zero pairwise cosine similarity
        assert cl.should_warp(min_coherence=0.3) is False
