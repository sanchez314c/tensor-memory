"""
Tests for tensor_memory.lambda_layer — LambdaLayer geometric knowledge encoding.
"""

import numpy as np
import pytest

from tensor_memory.lambda_layer import LambdaLayer


DIM = 768


class TestConceptAnchors:
    def test_encode_rule_adds_anchor(self, random_embedding):
        """encode_rule should add an anchor to the anchors list."""
        ll = LambdaLayer(dim=DIM)
        emb = random_embedding()

        assert len(ll.anchors) == 0

        ll.encode_rule("always greet the user", emb, boost=0.2, radius=0.3)

        assert len(ll.anchors) == 1
        assert ll.anchors[0]["label"] == "always greet the user"
        assert ll.anchors[0]["boost"] == pytest.approx(0.2)
        assert ll.anchors[0]["radius"] == pytest.approx(0.3)

    def test_anchor_boost_at_center(self, random_embedding):
        """Boost at the exact anchor center should equal the boost value."""
        ll = LambdaLayer(dim=DIM)
        center = random_embedding()
        boost_val = 0.25

        ll.encode_rule("test rule", center, boost=boost_val, radius=0.3)

        # Query the boost at the exact center
        computed = ll.compute_anchor_boost(center)

        # exp(-0 / ...) = 1.0, so boost should be boost_val * 1.0
        assert computed == pytest.approx(boost_val, abs=1e-5)

    def test_anchor_boost_far_away(self, random_embedding):
        """Boost far from the anchor center should be near zero."""
        ll = LambdaLayer(dim=DIM)
        rng = np.random.default_rng(42)

        center = random_embedding()
        ll.encode_rule("test rule", center, boost=0.5, radius=0.1)

        # Create a vector far from the center (opposite direction)
        far_emb = -center
        far_emb = far_emb / np.linalg.norm(far_emb)

        computed = ll.compute_anchor_boost(far_emb)

        # dist_sq for opposite unit vectors = 4.0 (||c - (-c)||^2 = ||2c||^2 = 4)
        # exp(-4 / (2 * 0.01)) = exp(-200) ~ 0
        assert computed < 1e-6

    def test_multiple_anchors_accumulate(self, random_embedding):
        """Multiple anchors should sum their boosts."""
        ll = LambdaLayer(dim=DIM)
        center = random_embedding()

        ll.encode_rule("rule1", center, boost=0.1, radius=0.5)
        ll.encode_rule("rule2", center, boost=0.2, radius=0.5)

        total = ll.compute_anchor_boost(center)

        # At the exact center, each contributes its full boost
        assert total == pytest.approx(0.3, abs=1e-5)

    def test_no_anchors_returns_zero(self, random_embedding):
        """compute_anchor_boost with no anchors should return 0.0."""
        ll = LambdaLayer(dim=DIM)
        emb = random_embedding()
        assert ll.compute_anchor_boost(emb) == 0.0


class TestCategoryBiases:
    def test_category_bias_set_and_get(self):
        """set_category_bias and get_category_bias should store and retrieve values."""
        ll = LambdaLayer(dim=DIM)

        ll.set_category_bias("code", 0.3)
        ll.set_category_bias("personal", -0.1)

        assert ll.get_category_bias("code") == pytest.approx(0.3)
        assert ll.get_category_bias("personal") == pytest.approx(-0.1)
        assert ll.get_category_bias("nonexistent") == 0.0

    def test_compute_category_boost_with_tags(self):
        """compute_category_boost should sum biases for matching tags."""
        ll = LambdaLayer(dim=DIM)

        ll.set_category_bias("code", 0.2)
        ll.set_category_bias("python", 0.15)
        ll.set_category_bias("work", 0.1)

        # Tags that match two categories
        boost = ll.compute_category_boost(["code", "python"])
        assert boost == pytest.approx(0.35)

        # No matching tags
        boost = ll.compute_category_boost(["cooking", "music"])
        assert boost == pytest.approx(0.0)

        # Empty tags
        boost = ll.compute_category_boost([])
        assert boost == pytest.approx(0.0)


class TestQueryProjection:
    def test_transform_query_identity_no_projection(self, random_embedding):
        """With no skills encoded, transform_query should return the input unchanged."""
        ll = LambdaLayer(dim=DIM)
        query = random_embedding()

        transformed = ll.transform_query(query)

        np.testing.assert_array_equal(transformed, query)

    def test_transform_query_after_skill(self, random_embedding):
        """After encoding a skill, transform_query should modify the query."""
        ll = LambdaLayer(dim=DIM)
        rng = np.random.default_rng(99)

        skill_emb = random_embedding()
        keyword_embs = rng.standard_normal((3, DIM)).astype(np.float32)
        # Normalize keyword embeddings
        norms = np.linalg.norm(keyword_embs, axis=1, keepdims=True)
        keyword_embs /= norms

        ll.encode_skill(skill_emb, keyword_embs, strength=0.1)

        query = random_embedding()
        transformed = ll.transform_query(query)

        # Transformed should be different from original
        assert not np.allclose(transformed, query, atol=1e-6)
        # But should still be unit-norm
        np.testing.assert_allclose(np.linalg.norm(transformed), 1.0, atol=1e-5)

    def test_transform_query_unit_norm(self, random_embedding):
        """transform_query output should always be unit-norm."""
        ll = LambdaLayer(dim=DIM)
        rng = np.random.default_rng(101)

        # Encode multiple skills
        for _ in range(5):
            skill = rng.standard_normal(DIM).astype(np.float32)
            skill /= np.linalg.norm(skill)
            keywords = rng.standard_normal((2, DIM)).astype(np.float32)
            norms = np.linalg.norm(keywords, axis=1, keepdims=True)
            keywords /= norms
            ll.encode_skill(skill, keywords, strength=0.05)

        query = random_embedding()
        transformed = ll.transform_query(query)
        np.testing.assert_allclose(np.linalg.norm(transformed), 1.0, atol=1e-5)


class TestLambdaPersistence:
    def test_save_and_load(self, tmp_path, random_embedding):
        """Save and load should preserve all lambda layer state."""
        ll = LambdaLayer(dim=DIM, proj_rank=8)
        rng = np.random.default_rng(200)

        # Add anchors
        emb1 = random_embedding()
        emb2 = random_embedding()
        ll.encode_rule("rule one", emb1, boost=0.3, radius=0.2)
        ll.encode_rule("rule two", emb2, boost=0.15, radius=0.4)

        # Add category biases
        ll.set_category_bias("code", 0.25)
        ll.set_category_bias("docs", -0.1)

        # Add a skill projection
        skill = rng.standard_normal(DIM).astype(np.float32)
        skill /= np.linalg.norm(skill)
        keywords = rng.standard_normal((3, DIM)).astype(np.float32)
        norms = np.linalg.norm(keywords, axis=1, keepdims=True)
        keywords /= norms
        ll.encode_skill(skill, keywords, strength=0.05)

        save_path = str(tmp_path / "lambda")
        ll.save(save_path)

        loaded = LambdaLayer.load(save_path)

        # Verify anchors
        assert len(loaded.anchors) == 2
        assert loaded.anchors[0]["label"] == "rule one"
        assert loaded.anchors[1]["label"] == "rule two"
        assert loaded.anchors[0]["boost"] == pytest.approx(0.3)
        np.testing.assert_allclose(
            loaded.anchors[0]["center"], ll.anchors[0]["center"], atol=1e-5
        )

        # Verify category biases
        assert loaded.get_category_bias("code") == pytest.approx(0.25)
        assert loaded.get_category_bias("docs") == pytest.approx(-0.1)

        # Verify projection works the same
        query = random_embedding()
        orig_transformed = ll.transform_query(query)
        loaded_transformed = loaded.transform_query(query)
        np.testing.assert_allclose(loaded_transformed, orig_transformed, atol=1e-5)

    def test_save_and_load_empty(self, tmp_path):
        """Saving and loading an empty lambda layer should work."""
        ll = LambdaLayer(dim=DIM)
        save_path = str(tmp_path / "lambda_empty")
        ll.save(save_path)

        loaded = LambdaLayer.load(save_path)
        assert len(loaded.anchors) == 0
        assert loaded.category_biases == {}
        assert loaded._proj_col == 0
