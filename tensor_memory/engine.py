"""
TensoMetricEngine — The complete retrieval pipeline orchestrator.

Pipeline: embed → lambda_transform → curvature_warp → search → rank → return

Wires all layers (metric, curvature, lambda, stress-energy, geodesic, compaction)
into a single coherent retrieval system inspired by the Einstein Field Equations.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from tensor_memory.compaction import ContextCompactor
from tensor_memory.curvature import CurvatureLayer
from tensor_memory.embeddings import OllamaEmbedder
from tensor_memory.geodesic import GeodesicRetriever
from tensor_memory.lambda_layer import LambdaLayer
from tensor_memory.metric import MetricLayer
from tensor_memory.store import VectorStore
from tensor_memory.stress_energy import StressEnergyLayer
from tensor_memory.types import (
    CompactionResult,
    EngineConfig,
    Memory,
    RetrievalResult,
)


class TensoMetricEngine:
    """
    The complete Tenso-Metric retrieval pipeline.

    G_μν + Λg_μν = (8πG/c⁴) T_μν

    Where each layer maps to an EFE component:
      - metric (g_μν): learned similarity that evolves from feedback
      - curvature (G_μν): context-dependent retrieval warping
      - lambda_layer (Λg_μν): persistent knowledge as retrieval bias
      - stress_energy (T_μν): multi-signal importance scoring
      - geodesic: multi-hop iterative retrieval
      - compactor: importance-threshold context partitioning
    """

    def __init__(self, config: EngineConfig | None = None):
        self.config = config or EngineConfig()
        dim = self.config.dim

        # Initialize all layers
        self.embedder = OllamaEmbedder(
            model=self.config.model,
            base_url=self.config.ollama_url,
        )
        self.store = VectorStore(dim=dim)
        self.metric = MetricLayer(
            dim=dim,
            rank=self.config.metric_rank,
            learning_rate=self.config.metric_lr,
        )
        self.curvature = CurvatureLayer(
            dim=dim,
            context_rank=self.config.curvature_rank,
        )
        self.lambda_layer = LambdaLayer(dim=dim)
        self.stress_energy = StressEnergyLayer(
            recency_halflife=self.config.recency_halflife,
        )
        self.geodesic = GeodesicRetriever(
            store=self.store,
            metric=self.metric,
            lambda_layer=self.lambda_layer,
            curvature=self.curvature,
            max_hops=self.config.geodesic_max_hops,
            beam_width=self.config.geodesic_beam_width,
        )
        self.compactor = ContextCompactor(
            max_tokens=self.config.compaction_max_tokens,
            collapse_threshold=self.config.compaction_threshold,
        )

        # Track context state
        self._context_messages: list[dict] = []
        self._context_embeddings: np.ndarray | None = None
        self._current_turn: int = 0

        # Ablation flags — disable layers for benchmarking
        self.use_metric = True
        self.use_curvature = True
        self.use_lambda = True
        self.use_geodesic = True
        self.use_importance = True

        # Stats tracking
        self._query_count = 0
        self._feedback_count = 0
        self._total_query_time = 0.0

    async def add_memory(
        self,
        text: str,
        metadata: dict[str, Any] | None = None,
        tags: list[str] | None = None,
        source: str = "user",
        importance: float | None = None,
    ) -> Memory:
        """Embed text and add to the vector store."""
        embedding = await self.embedder.embed(text)

        if importance is None:
            importance = self.stress_energy.compute_memory_importance(
                text, tags or [], age_turns=0
            )

        memory = Memory(
            text=text,
            embedding=embedding,
            metadata=metadata or {},
            importance=importance,
            source=source,
            tags=tags or [],
        )
        self.store.add(memory, embedding)
        return memory

    async def add_memories_batch(
        self,
        texts: list[str],
        metadata_list: list[dict] | None = None,
        tags_list: list[list[str]] | None = None,
        source: str = "batch",
    ) -> list[Memory]:
        """Batch embed and add multiple memories."""
        embeddings = await self.embedder.embed_batch(texts)
        memories = []

        for i, (text, emb) in enumerate(zip(texts, embeddings)):
            tags = tags_list[i] if tags_list else []
            meta = metadata_list[i] if metadata_list else {}
            importance = self.stress_energy.compute_memory_importance(
                text, tags, age_turns=0
            )
            memory = Memory(
                text=text,
                embedding=emb,
                metadata=meta,
                importance=importance,
                source=source,
                tags=tags,
            )
            memories.append(memory)

        emb_array = np.array([m.embedding for m in memories])
        self.store.add_batch(memories, emb_array)
        return memories

    async def query(
        self,
        text: str,
        context: list[str] | None = None,
        use_geodesic: bool | None = None,
        hops: int | None = None,
        top_k: int = 10,
    ) -> list[RetrievalResult]:
        """
        Full retrieval pipeline.

        Pipeline steps:
        1. Embed query
        2. Lambda transform (persistent bias)
        3. Set context curvature (if context provided)
        4. Curvature warp query
        5. Search (geodesic multi-hop or direct)
        6. Rank by importance
        7. Return results with full score breakdown
        """
        start_time = time.time()
        self._query_count += 1

        if self.store.count == 0:
            return []

        # Step 1: Embed query
        query_embed = await self.embedder.embed(text)

        # Step 2: Lambda transform
        if self.use_lambda:
            query_embed = self.lambda_layer.transform_query(query_embed)

        # Step 3: Update curvature from context if provided
        if context and self.use_curvature:
            await self._update_context(context)

        # Step 4: Curvature warp
        if self.use_curvature and self.curvature.should_warp(
            self.config.curvature_coherence_gate
        ):
            query_embed = self.curvature.warp_query(
                query_embed, strength=self.config.curvature_strength
            )

        # Step 5: Search
        should_geodesic = (
            use_geodesic if use_geodesic is not None else self.use_geodesic
        )
        effective_hops = hops if hops is not None else self.config.geodesic_max_hops

        if should_geodesic and effective_hops > 1:
            results = self.geodesic.retrieve(
                query_embed, top_k=top_k
            )
        else:
            # Direct single-hop search
            if self.use_metric:
                # Store calls metric_fn(embeddings, query) -- candidates first
                def _metric_fn(c: np.ndarray, q: np.ndarray) -> np.ndarray:
                    return self.metric.batch_similarity(q, c)

                results = self.store.search(query_embed, k=top_k, metric_fn=_metric_fn)
            else:
                results = self.store.search(query_embed, k=top_k)

            # Apply lambda boosts to direct search results
            if self.use_lambda:
                # Build O(1) id->index map for this result set only.
                id_to_idx: dict[str, int] = {
                    m.id: i for i, m in enumerate(self.store.memories)
                }
                for r in results:
                    idx = id_to_idx.get(r.memory.id)
                    if idx is not None:
                        anchor_boost = self.lambda_layer.compute_anchor_boost(
                            self.store.embeddings[idx]
                        )
                        cat_boost = self.lambda_layer.compute_category_boost(
                            r.memory.tags
                        )
                        total_boost = anchor_boost + cat_boost
                        r.score *= 1.0 + total_boost
                        r.breakdown["lambda_boost"] = total_boost

        # Step 6: Apply importance weighting
        if self.use_importance:
            for r in results:
                importance = r.memory.importance
                r.score *= 0.5 + 0.5 * importance
                r.breakdown["importance_weight"] = importance

        # Sort by final score
        results.sort(key=lambda r: r.score, reverse=True)

        elapsed = time.time() - start_time
        self._total_query_time += elapsed

        return results[:top_k]

    async def query_baseline(
        self, text: str, top_k: int = 10
    ) -> list[RetrievalResult]:
        """Baseline cosine similarity search — no layers, for A/B comparison."""
        if self.store.count == 0:
            return []
        query_embed = await self.embedder.embed(text)
        return self.store.search(query_embed, k=top_k)

    async def query_with_comparison(
        self,
        text: str,
        context: list[str] | None = None,
        top_k: int = 10,
    ) -> dict:
        """
        Run both tensor and baseline queries, return comparison data.
        Ensures both queries run on the exact same state snapshot.
        """
        # Baseline query (plain cosine)
        t0 = time.time()
        baseline_results = await self.query_baseline(text, top_k=top_k)
        baseline_time = (time.time() - t0) * 1000

        # Full tensor pipeline query
        t0 = time.time()
        tensor_results = await self.query(text, context=context, top_k=top_k)
        tensor_time = (time.time() - t0) * 1000

        # Compute comparison stats
        baseline_ids = {r.memory.id for r in baseline_results}
        tensor_ids = {r.memory.id for r in tensor_results}

        unique_to_tensor = tensor_ids - baseline_ids
        unique_to_baseline = baseline_ids - tensor_ids

        baseline_avg_score = (
            sum(r.score for r in baseline_results) / len(baseline_results)
            if baseline_results else 0.0
        )
        tensor_avg_score = (
            sum(r.score for r in tensor_results) / len(tensor_results)
            if tensor_results else 0.0
        )

        return {
            "baseline": baseline_results,
            "tensor": tensor_results,
            "comparison": {
                "baseline_time_ms": round(baseline_time, 2),
                "tensor_time_ms": round(tensor_time, 2),
                "baseline_avg_score": round(baseline_avg_score, 4),
                "tensor_avg_score": round(tensor_avg_score, 4),
                "unique_to_tensor": len(unique_to_tensor),
                "unique_to_baseline": len(unique_to_baseline),
                "overlap": len(baseline_ids & tensor_ids),
            },
        }

    async def feedback(
        self,
        query_text: str,
        good_ids: list[str],
        bad_ids: list[str],
    ) -> float:
        """
        Submit contrastive feedback to train the metric layer.

        Returns average loss across all triplets generated.
        """
        self._feedback_count += 1
        query_embed = await self.embedder.embed(query_text)

        # Build an O(1) index once rather than doing O(n) scans per id pair.
        id_to_index: dict[str, int] = {
            m.id: i for i, m in enumerate(self.store.memories)
        }

        losses = []
        for good_id in good_ids:
            good_idx = id_to_index.get(good_id)
            if good_idx is None:
                continue
            good_embed = self.store.embeddings[good_idx]

            for bad_id in bad_ids:
                bad_idx = id_to_index.get(bad_id)
                if bad_idx is None:
                    continue
                bad_embed = self.store.embeddings[bad_idx]

                loss = self.metric.update(query_embed, good_embed, bad_embed)
                losses.append(loss)

        return np.mean(losses) if losses else 0.0

    async def set_context(self, messages: list[dict[str, str]]) -> None:
        """Update the curvature layer from conversation context."""
        texts = [m.get("content", "") for m in messages if m.get("content")]
        if not texts:
            return
        await self._update_context(texts)
        self._context_messages = messages
        self._current_turn = len(messages)

    async def _update_context(self, texts: list[str]) -> None:
        """Embed context texts and compute curvature."""
        context_embeddings = await self.embedder.embed_batch(texts)
        importance = np.ones(len(texts), dtype=np.float32)

        if self._context_messages and len(self._context_messages) == len(texts):
            importance = self.stress_energy.compute_importance(
                [{"role": "user", "content": t, "turn": i}
                 for i, t in enumerate(texts)],
                current_turn=len(texts),
            )

        self._context_embeddings = context_embeddings
        self.curvature.compute_from_context(context_embeddings, importance)

    def encode_rule(
        self, text: str, embedding: np.ndarray, boost: float = 0.15
    ) -> None:
        """Encode a persistent rule as a Lambda concept anchor."""
        self.lambda_layer.encode_rule(text, embedding, boost=boost)

    async def encode_rule_text(self, text: str, boost: float = 0.15) -> None:
        """Encode a persistent rule from text (embeds automatically)."""
        embedding = await self.embedder.embed(text)
        self.lambda_layer.encode_rule(text, embedding, boost=boost)

    def compact_context(
        self, messages: list[dict], importance_scores: np.ndarray
    ) -> CompactionResult:
        """Run context compaction (gravitational collapse)."""
        return self.compactor.compact(messages, importance_scores)

    def set_ablation(
        self,
        metric: bool = True,
        curvature: bool = True,
        lambda_: bool = True,
        geodesic: bool = True,
        importance: bool = True,
    ) -> None:
        """Configure which layers are active (for benchmarking)."""
        self.use_metric = metric
        self.use_curvature = curvature
        self.use_lambda = lambda_
        self.use_geodesic = geodesic
        self.use_importance = importance

    def save_state(self, path: str) -> None:
        """Serialize full engine state to disk."""
        state_dir = Path(path)
        state_dir.mkdir(parents=True, exist_ok=True)

        self.store.save(str(state_dir / "store"))
        self.metric.save(str(state_dir / "metric.npz"))
        self.lambda_layer.save(str(state_dir / "lambda"))
        self.embedder.save_cache(str(state_dir / "embed_cache.pkl"))

        config_data = {
            "config": self.config.to_dict(),
            "stats": self.get_stats(),
        }
        with open(state_dir / "engine_config.json", "w") as f:
            json.dump(config_data, f, indent=2)

    def load_state(self, path: str) -> None:
        """Restore full engine state from disk."""
        state_dir = Path(path)
        if not state_dir.exists():
            return

        store_path = str(state_dir / "store")
        if (state_dir / "store_embeddings.npy").exists():
            self.store.load(store_path)

        metric_path = str(state_dir / "metric.npz")
        if (state_dir / "metric.npz").exists():
            self.metric.load(metric_path)

        lambda_path = str(state_dir / "lambda")
        if (state_dir / "lambda_anchors.json").exists():
            self.lambda_layer.load(lambda_path)

        cache_path = str(state_dir / "embed_cache.pkl")
        if os.path.exists(cache_path):
            self.embedder.load_cache(cache_path)

    def get_stats(self) -> dict:
        """Return current engine statistics."""
        return {
            "memory_count": self.store.count,
            "query_count": self._query_count,
            "feedback_count": self._feedback_count,
            "metric_training_steps": self.metric.training_steps,
            "metric_avg_loss": self.metric.training_loss,
            "lambda_stats": self.lambda_layer.stats(),
            "curvature_active": self.curvature.basis is not None,
            "curvature_coherence": self.curvature.coherence_score(),
            "cache_stats": {
                "hits": self.embedder.cache_hits,
                "misses": self.embedder.cache_misses,
            },
            "avg_query_time_ms": (
                (self._total_query_time / max(self._query_count, 1)) * 1000
            ),
            "ablation": {
                "metric": self.use_metric,
                "curvature": self.use_curvature,
                "lambda": self.use_lambda,
                "geodesic": self.use_geodesic,
                "importance": self.use_importance,
            },
        }
