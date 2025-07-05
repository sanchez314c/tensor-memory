"""
Tests for tensor_memory.store — VectorStore brute-force similarity search.
"""

import numpy as np
import pytest

from tensor_memory.types import Memory
from tensor_memory.store import VectorStore


DIM = 768


class TestVectorStoreAdd:
    def test_add_single_memory(self, random_embedding):
        """Adding a single memory should increment count and store the embedding."""
        store = VectorStore(dim=DIM)
        emb = random_embedding()
        mem = Memory(text="test memory")

        store.add(mem, emb)

        assert store.count == 1
        assert store.embeddings is not None
        assert store.embeddings.shape == (1, DIM)
        assert store.memories[0].id == mem.id

    def test_add_batch(self, random_embeddings, sample_memories):
        """add_batch should add multiple memories at once."""
        store = VectorStore(dim=DIM)
        n = 20
        memories = sample_memories(n)
        embeddings = random_embeddings(n)

        store.add_batch(memories, embeddings)

        assert store.count == n
        assert store.embeddings.shape == (n, DIM)

    def test_add_normalizes_embeddings(self):
        """Embeddings should be L2-normalized after insertion."""
        store = VectorStore(dim=DIM)
        # Create a non-unit vector
        emb = np.ones(DIM, dtype=np.float32) * 5.0
        mem = Memory(text="unnormalized")

        store.add(mem, emb)

        norms = np.linalg.norm(store.embeddings, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-6)


class TestVectorStoreSearch:
    def test_search_returns_top_k(self, vector_store_with_data, random_embedding):
        """Search should return exactly k results when store has enough data."""
        store = vector_store_with_data
        query = random_embedding()

        results = store.search(query, k=5)

        assert len(results) == 5
        # Scores should be sorted descending
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_search_empty_store_returns_empty(self, random_embedding):
        """Searching an empty store should return an empty list."""
        store = VectorStore(dim=DIM)
        query = random_embedding()

        results = store.search(query, k=5)

        assert results == []

    def test_search_with_custom_metric_fn(self, random_embedding):
        """Custom metric_fn should be used instead of cosine similarity."""
        store = VectorStore(dim=DIM)

        # Add 3 memories
        for i in range(3):
            emb = random_embedding()
            store.add(Memory(text=f"mem {i}"), emb)

        query = random_embedding()

        # Custom metric: return constant scores [0.9, 0.1, 0.5]
        fixed_scores = np.array([0.9, 0.1, 0.5])

        def custom_fn(embeddings, q):
            return fixed_scores

        results = store.search(query, k=3, metric_fn=custom_fn)

        assert len(results) == 3
        # First result should have the highest fixed score
        assert abs(results[0].score - 0.9) < 1e-6
        assert abs(results[1].score - 0.5) < 1e-6
        assert abs(results[2].score - 0.1) < 1e-6

    def test_search_cosine_ordering(self, random_embedding):
        """Vectors closer to the query should score higher in cosine similarity."""
        store = VectorStore(dim=DIM)
        query = random_embedding()

        # Create a "close" vector: query + small noise
        rng = np.random.default_rng(99)
        close_emb = query + rng.standard_normal(DIM).astype(np.float32) * 0.05
        close_emb = close_emb / np.linalg.norm(close_emb)

        # Create a "far" vector: nearly orthogonal
        far_emb = rng.standard_normal(DIM).astype(np.float32)
        far_emb = far_emb / np.linalg.norm(far_emb)

        store.add(Memory(text="far"), far_emb)
        store.add(Memory(text="close"), close_emb)

        results = store.search(query, k=2)

        assert results[0].memory.text == "close"
        assert results[0].score > results[1].score

    def test_search_k_larger_than_count(self, random_embedding):
        """When k > count, should return all available memories."""
        store = VectorStore(dim=DIM)
        emb = random_embedding()
        store.add(Memory(text="only one"), emb)

        results = store.search(emb, k=10)
        assert len(results) == 1


class TestVectorStoreLookup:
    def test_get_by_id_found_and_not_found(self, random_embedding):
        """get_by_id should return Memory when found, None when not."""
        store = VectorStore(dim=DIM)
        emb = random_embedding()
        mem = Memory(text="findme")
        store.add(mem, emb)

        found = store.get_by_id(mem.id)
        assert found is not None
        assert found.text == "findme"

        not_found = store.get_by_id("nonexistent_id")
        assert not_found is None

    def test_remove_memory(self, random_embedding):
        """remove should delete memory and its embedding, return True if found."""
        store = VectorStore(dim=DIM)
        embs = [random_embedding() for _ in range(3)]
        mems = [Memory(text=f"mem {i}") for i in range(3)]

        for m, e in zip(mems, embs):
            store.add(m, e)

        assert store.count == 3

        removed = store.remove(mems[1].id)
        assert removed is True
        assert store.count == 2
        assert store.get_by_id(mems[1].id) is None
        assert store.embeddings.shape == (2, DIM)

        # Removing non-existent should return False
        assert store.remove("nonexistent") is False

    def test_remove_last_memory_sets_embeddings_none(self, random_embedding):
        """Removing the last memory should set embeddings to None."""
        store = VectorStore(dim=DIM)
        emb = random_embedding()
        mem = Memory(text="sole memory")
        store.add(mem, emb)

        store.remove(mem.id)
        assert store.count == 0
        assert store.embeddings is None


class TestVectorStorePersistence:
    def test_save_and_load(self, tmp_path, random_embeddings, sample_memories):
        """Save and load should produce an identical store."""
        store = VectorStore(dim=DIM)
        n = 15
        mems = sample_memories(n)
        embs = random_embeddings(n)
        store.add_batch(mems, embs)

        save_path = str(tmp_path / "test_store")
        store.save(save_path)

        loaded = VectorStore.load(save_path)

        assert loaded.dim == store.dim
        assert loaded.count == store.count
        assert loaded.embeddings.shape == store.embeddings.shape
        np.testing.assert_allclose(loaded.embeddings, store.embeddings, atol=1e-6)

        for orig, rest in zip(store.memories, loaded.memories):
            assert orig.id == rest.id
            assert orig.text == rest.text
            assert orig.tags == rest.tags

    def test_save_and_load_empty_store(self, tmp_path):
        """Saving and loading an empty store should work."""
        store = VectorStore(dim=DIM)
        save_path = str(tmp_path / "empty_store")
        store.save(save_path)

        loaded = VectorStore.load(save_path)
        assert loaded.count == 0
        assert loaded.embeddings is None
