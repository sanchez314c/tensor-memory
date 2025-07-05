"""
Tests for tensor_memory.geodesic — GeodesicRetriever multi-hop retrieval.
"""

import numpy as np
import pytest

from tensor_memory.types import Memory
from tensor_memory.store import VectorStore
from tensor_memory.metric import MetricLayer
from tensor_memory.curvature import CurvatureLayer
from tensor_memory.lambda_layer import LambdaLayer
from tensor_memory.geodesic import GeodesicRetriever


DIM = 768


def _build_retriever(store: VectorStore, **kwargs) -> GeodesicRetriever:
    """Helper to build a GeodesicRetriever with fresh layers."""
    metric = MetricLayer(dim=DIM, rank=16)
    lambda_layer = LambdaLayer(dim=DIM)
    curvature = CurvatureLayer(dim=DIM, context_rank=8)
    defaults = dict(
        max_hops=3,
        beam_width=5,
        momentum_decay=0.7,
        quality_gate=0.5,
        overlap_threshold=0.8,
    )
    defaults.update(kwargs)
    return GeodesicRetriever(
        store=store,
        metric=metric,
        lambda_layer=lambda_layer,
        curvature=curvature,
        **defaults,
    )


class TestGeodesicRetrieve:
    def test_retrieve_returns_results(self, vector_store_with_data, random_embedding):
        """Basic smoke test: retrieve should return non-empty results from a populated store."""
        retriever = _build_retriever(vector_store_with_data)
        query = random_embedding()

        results = retriever.retrieve(query, top_k=10)

        assert len(results) > 0
        assert len(results) <= 10

        # All results should have valid scores
        for r in results:
            assert isinstance(r.score, float)
            assert r.memory.text != ""

    def test_retrieve_empty_store(self, random_embedding):
        """Retrieve from an empty store should return empty list."""
        store = VectorStore(dim=DIM)
        retriever = _build_retriever(store)
        query = random_embedding()

        results = retriever.retrieve(query, top_k=5)

        assert results == []

    def test_retrieve_with_small_store(self, random_embedding):
        """Retrieve should work with a store that has fewer items than beam_width."""
        store = VectorStore(dim=DIM)
        rng = np.random.default_rng(42)

        for i in range(3):
            emb = rng.standard_normal(DIM).astype(np.float32)
            emb = emb / np.linalg.norm(emb)
            mem = Memory(text=f"small store item {i}", importance=0.5)
            store.add(mem, emb)

        retriever = _build_retriever(store, beam_width=5)
        query = random_embedding()

        results = retriever.retrieve(query, top_k=10)
        assert len(results) > 0
        assert len(results) <= 3


class TestGeodesicHops:
    def test_hop_numbers_assigned(self, vector_store_with_data, random_embedding):
        """Results should have hop_number set (at least hop 0 should exist)."""
        retriever = _build_retriever(vector_store_with_data, max_hops=3)
        query = random_embedding()

        results = retriever.retrieve(query, top_k=20)

        assert len(results) > 0

        # At least some results should be from hop 0
        hop_numbers = [r.hop_number for r in results]
        assert 0 in hop_numbers

    def test_single_hop_mode(self, vector_store_with_data, random_embedding):
        """With max_hops=1, all results should be from hop 0."""
        retriever = _build_retriever(vector_store_with_data, max_hops=1)
        query = random_embedding()

        results = retriever.retrieve(query, top_k=10)

        for r in results:
            assert r.hop_number == 0


class TestGeodesicDeduplication:
    def test_deduplication(self, vector_store_with_data, random_embedding):
        """No duplicate memory IDs should appear in results."""
        retriever = _build_retriever(vector_store_with_data, max_hops=3)
        query = random_embedding()

        results = retriever.retrieve(query, top_k=20)

        ids = [r.memory.id for r in results]
        assert len(ids) == len(set(ids)), "Duplicate memory IDs found in results"


class TestGeodesicScoring:
    def test_results_sorted_by_score(self, vector_store_with_data, random_embedding):
        """Final results should be sorted by score descending."""
        retriever = _build_retriever(vector_store_with_data)
        query = random_embedding()

        results = retriever.retrieve(query, top_k=15)

        if len(results) > 1:
            scores = [r.score for r in results]
            assert scores == sorted(scores, reverse=True)

    def test_breakdown_populated(self, vector_store_with_data, random_embedding):
        """Each result should have a populated breakdown dict."""
        retriever = _build_retriever(vector_store_with_data)
        query = random_embedding()

        results = retriever.retrieve(query, top_k=5)

        for r in results:
            assert "base_similarity" in r.breakdown
            assert "lambda_boost" in r.breakdown
            assert "importance_weight" in r.breakdown
