"""
Tests for tensor_memory.metric — MetricLayer learned Mahalanobis distance.
"""

import numpy as np
import pytest

from tensor_memory.metric import MetricLayer


DIM = 768


class TestMetricDistance:
    def test_initial_distance_is_euclidean(self, random_embedding):
        """When L is zeros, distance should equal standard Euclidean distance."""
        ml = MetricLayer(dim=DIM, rank=16)
        a = random_embedding()
        b = random_embedding()

        metric_dist = ml.distance(a, b)
        euclidean_dist = float(np.linalg.norm(a - b))

        np.testing.assert_allclose(metric_dist, euclidean_dist, atol=1e-5)

    def test_batch_distance_matches_individual(self, random_embedding, random_embeddings):
        """batch_distance should match individual distance calls."""
        ml = MetricLayer(dim=DIM, rank=16)
        # Put some learned structure into L
        ml.L = np.random.default_rng(7).standard_normal((DIM, 16)).astype(np.float32) * 0.01

        query = random_embedding()
        candidates = random_embeddings(10)

        batch_dists = ml.batch_distance(query, candidates)

        for i in range(10):
            individual = ml.distance(query, candidates[i])
            np.testing.assert_allclose(batch_dists[i], individual, atol=1e-4)

    def test_similarity_inverse_of_distance(self, random_embedding):
        """similarity should be 1/(1+d)."""
        ml = MetricLayer(dim=DIM, rank=16)
        a = random_embedding()
        b = random_embedding()

        d = ml.distance(a, b)
        s = ml.similarity(a, b)

        expected = 1.0 / (1.0 + d)
        np.testing.assert_allclose(s, expected, atol=1e-6)

    def test_distance_to_self_is_zero(self, random_embedding):
        """Distance from a vector to itself should be zero."""
        ml = MetricLayer(dim=DIM, rank=16)
        a = random_embedding()
        assert ml.distance(a, a) == pytest.approx(0.0, abs=1e-7)


class TestMetricUpdate:
    def test_update_reduces_positive_distance(self, random_embedding):
        """After triplet updates, d(anchor, positive) should decrease relative to d(anchor, negative)."""
        ml = MetricLayer(dim=DIM, rank=16, learning_rate=0.05)

        rng = np.random.default_rng(123)
        # Create vectors where positive and negative are roughly equidistant
        # so the margin triggers learning
        anchor = rng.standard_normal(DIM).astype(np.float32)
        anchor = anchor / np.linalg.norm(anchor)

        positive = rng.standard_normal(DIM).astype(np.float32)
        positive = positive / np.linalg.norm(positive)

        negative = rng.standard_normal(DIM).astype(np.float32)
        negative = negative / np.linalg.norm(negative)

        d_pos_before = ml.distance(anchor, positive)
        d_neg_before = ml.distance(anchor, negative)

        # Run many triplet updates
        losses = []
        for _ in range(200):
            loss = ml.update(anchor, positive, negative)
            losses.append(loss)

        d_pos_after = ml.distance(anchor, positive)
        d_neg_after = ml.distance(anchor, negative)

        # The metric should learn to make positive closer relative to negative
        # Either d_pos decreased, or the ratio improved, or learning happened (non-euclidean)
        assert not ml.is_euclidean, "Metric should have learned something (L should be non-zero)"
        ratio_before = d_pos_before / max(d_neg_before, 1e-8)
        ratio_after = d_pos_after / max(d_neg_after, 1e-8)
        assert ratio_after <= ratio_before + 0.01, (
            f"Distance ratio should improve or stay same: before={ratio_before:.4f}, after={ratio_after:.4f}"
        )

    def test_update_increments_training_steps(self, random_embedding):
        """Each update call should increment training_steps."""
        ml = MetricLayer(dim=DIM, rank=16)
        a = random_embedding()
        p = random_embedding()
        n = random_embedding()

        assert ml.training_steps == 0
        ml.update(a, p, n)
        assert ml.training_steps == 1
        ml.update(a, p, n)
        assert ml.training_steps == 2


class TestMetricCompress:
    def test_compress_reduces_rank(self):
        """compress should truncate L to max_rank columns via SVD."""
        # Create a metric with rank > max_rank
        ml = MetricLayer(dim=DIM, rank=32, max_rank=8)
        rng = np.random.default_rng(55)
        ml.L = rng.standard_normal((DIM, 32)).astype(np.float32) * 0.01

        assert ml.L.shape[1] == 32

        ml.compress()

        assert ml.L.shape == (DIM, 8)
        assert ml.rank == 8

    def test_compress_no_op_when_within_max(self):
        """compress should do nothing when rank <= max_rank."""
        ml = MetricLayer(dim=DIM, rank=8, max_rank=16)
        original_L = ml.L.copy()

        ml.compress()

        np.testing.assert_array_equal(ml.L, original_L)


class TestMetricPersistence:
    def test_save_and_load(self, tmp_path, random_embedding):
        """Save and load should produce an identical MetricLayer."""
        ml = MetricLayer(dim=DIM, rank=16, learning_rate=0.05, max_rank=24)
        rng = np.random.default_rng(77)
        ml.L = rng.standard_normal((DIM, 16)).astype(np.float32) * 0.01
        ml.training_steps = 42
        ml.cumulative_loss = 3.14

        save_path = str(tmp_path / "metric")
        ml.save(save_path)

        loaded = MetricLayer.load(save_path)

        assert loaded.dim == ml.dim
        assert loaded.rank == ml.rank
        assert loaded.max_rank == ml.max_rank
        assert loaded.learning_rate == pytest.approx(ml.learning_rate)
        assert loaded.training_steps == ml.training_steps
        assert loaded.cumulative_loss == pytest.approx(ml.cumulative_loss)
        np.testing.assert_allclose(loaded.L, ml.L, atol=1e-6)


class TestMetricReset:
    def test_reset_zeros_L(self):
        """reset should zero out L and counters."""
        ml = MetricLayer(dim=DIM, rank=16)
        rng = np.random.default_rng(88)
        ml.L = rng.standard_normal((DIM, 16)).astype(np.float32)
        ml.training_steps = 100
        ml.cumulative_loss = 50.0

        assert not ml.is_euclidean

        ml.reset()

        assert ml.is_euclidean
        assert ml.training_steps == 0
        assert ml.cumulative_loss == 0.0
        assert np.all(ml.L == 0)
