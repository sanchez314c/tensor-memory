"""
Geodesic Retrieval — Multi-hop iterative retrieval through curved embedding space.

Instead of single-hop nearest-neighbor, follows geodesics through the space,
collecting memories along momentum-based paths. Standard RAG only does hop 0.

Hop 0: direct query results
Hop 1: results related to hop-0 results (momentum-based)
Hop 2: hidden connections two steps away
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from tensor_memory.types import RetrievalResult

if TYPE_CHECKING:
    from tensor_memory.curvature import CurvatureLayer
    from tensor_memory.lambda_layer import LambdaLayer
    from tensor_memory.metric import MetricLayer
    from tensor_memory.store import VectorStore


class GeodesicRetriever:
    """Multi-hop retrieval with momentum through curved embedding space."""

    def __init__(
        self,
        store: VectorStore,
        metric: MetricLayer,
        lambda_layer: LambdaLayer,
        curvature: CurvatureLayer,
        max_hops: int = 3,
        beam_width: int = 5,
        momentum_decay: float = 0.7,
        quality_gate: float = 0.5,
        overlap_threshold: float = 0.8,
    ):
        self.store = store
        self.metric = metric
        self.lambda_layer = lambda_layer
        self.curvature = curvature
        self.max_hops = max_hops
        self.beam_width = beam_width
        self.momentum_decay = momentum_decay
        self.quality_gate = quality_gate
        self.overlap_threshold = overlap_threshold

    def retrieve(
        self,
        query_embed: np.ndarray,
        goal_embed: np.ndarray | None = None,
        top_k: int = 10,
    ) -> list[RetrievalResult]:
        """
        Walk through embedding space collecting memories.

        At each hop:
        1. Retrieve beam_width candidates at current position
        2. Score with metric + lambda + curvature
        3. Compute momentum: weighted centroid of top results
        4. New position: 0.4*centroid + 0.4*current + 0.2*momentum
        5. Apply curvature warp at new position

        Quality gate: reject hop-N results scoring < quality_gate * hop-0 average.
        Early termination: stop if > overlap_threshold overlap with previous hop.
        """
        if self.store.count == 0:
            return []

        all_results: list[RetrievalResult] = []
        seen_ids: set[str] = set()
        current_pos = query_embed.copy()
        momentum = np.zeros_like(query_embed)
        previous_pos = query_embed.copy()
        hop0_avg_score = 0.0

        for hop in range(self.max_hops):
            # Apply curvature warp at current position
            if self.curvature.basis is not None:
                warped_pos = self.curvature.warp_query(current_pos)
            else:
                warped_pos = current_pos

            # Retrieve candidates at current position
            candidates = self._search_at_position(warped_pos, self.beam_width * 2)

            # Filter already-seen
            new_candidates = [
                r for r in candidates if r.memory.id not in seen_ids
            ]

            if not new_candidates:
                break

            # Apply lambda boosts and metric adjustments
            scored = self._score_candidates(new_candidates, query_embed)

            # Sort by score descending
            scored.sort(key=lambda r: r.score, reverse=True)

            # Take top beam_width
            hop_results = scored[: self.beam_width]

            # Set hop number
            for r in hop_results:
                r.hop_number = hop

            # Quality gate
            if hop == 0:
                hop0_avg_score = (
                    np.mean([r.score for r in hop_results]) if hop_results else 0.0
                )
            else:
                min_score = self.quality_gate * hop0_avg_score
                hop_results = [r for r in hop_results if r.score >= min_score]

            if not hop_results:
                break

            # Check overlap with previous hop results
            if hop > 0:
                new_ids = {r.memory.id for r in hop_results}
                prev_ids = {r.memory.id for r in all_results[-self.beam_width :]}
                if prev_ids:
                    overlap = len(new_ids & prev_ids) / max(len(new_ids), 1)
                    if overlap >= self.overlap_threshold:
                        break

            # Accumulate results
            for r in hop_results:
                seen_ids.add(r.memory.id)
            all_results.extend(hop_results)

            # Compute next position using momentum
            if hop_results:
                # Weighted centroid of top results
                result_embeddings = []
                result_weights = []
                for r in hop_results:
                    if r.memory.embedding is not None:
                        result_embeddings.append(r.memory.embedding)
                        result_weights.append(r.score)
                    else:
                        idx = self._find_store_index(r.memory.id)
                        if idx is not None:
                            result_embeddings.append(self.store.embeddings[idx])
                            result_weights.append(r.score)

                if result_embeddings:
                    embs = np.array(result_embeddings)
                    weights = np.array(result_weights)
                    weights /= weights.sum() + 1e-8
                    centroid = (weights[:, None] * embs).sum(axis=0)

                    # Update momentum
                    momentum = (
                        self.momentum_decay * momentum
                        + (1 - self.momentum_decay) * (current_pos - previous_pos)
                    )

                    # If we have a goal, bias toward it
                    if goal_embed is not None:
                        goal_pull = 0.1 * (goal_embed - current_pos)
                        centroid = centroid + goal_pull

                    # New position: blend centroid, current, and momentum
                    previous_pos = current_pos.copy()
                    current_pos = 0.4 * centroid + 0.4 * current_pos + 0.2 * momentum

                    # Re-normalize
                    norm = np.linalg.norm(current_pos)
                    if norm > 1e-8:
                        current_pos = current_pos / norm

        # Final sort by score and return top_k
        all_results.sort(key=lambda r: r.score, reverse=True)
        return all_results[:top_k]

    def trace_reasoning_path(
        self,
        start_embed: np.ndarray,
        end_embed: np.ndarray,
        steps: int = 5,
        per_step: int = 3,
    ) -> list[RetrievalResult]:
        """
        Find the chain of memories between two concepts.
        Interpolate between start and end, retrieve at each waypoint.
        """
        if self.store.count == 0:
            return []

        path_results: list[RetrievalResult] = []
        seen_ids: set[str] = set()

        for i in range(steps + 1):
            t = i / max(steps, 1)
            # Spherical interpolation (slerp) for unit vectors
            waypoint = self._slerp(start_embed, end_embed, t)

            candidates = self._search_at_position(waypoint, per_step * 2)
            new_candidates = [r for r in candidates if r.memory.id not in seen_ids]

            scored = self._score_candidates(new_candidates, waypoint)
            scored.sort(key=lambda r: r.score, reverse=True)

            for r in scored[:per_step]:
                r.hop_number = i
                seen_ids.add(r.memory.id)
                path_results.append(r)

        return path_results

    def _search_at_position(
        self, position: np.ndarray, k: int
    ) -> list[RetrievalResult]:
        """Raw search at a position using the metric layer."""

        def metric_fn(candidates: np.ndarray, query: np.ndarray) -> np.ndarray:
            # Store calls metric_fn(embeddings, query) — candidates first
            return self.metric.batch_similarity(query, candidates)

        return self.store.search(position, k=k, metric_fn=metric_fn)

    def _score_candidates(
        self,
        candidates: list[RetrievalResult],
        original_query: np.ndarray,
    ) -> list[RetrievalResult]:
        """Apply lambda boosts and importance weighting to candidates."""
        for r in candidates:
            base_score = r.score

            # Lambda anchor boost
            if r.memory.embedding is not None:
                anchor_boost = self.lambda_layer.compute_anchor_boost(
                    r.memory.embedding
                )
            else:
                idx = self._find_store_index(r.memory.id)
                if idx is not None:
                    anchor_boost = self.lambda_layer.compute_anchor_boost(
                        self.store.embeddings[idx]
                    )
                else:
                    anchor_boost = 0.0

            # Category boost
            category_boost = self.lambda_layer.compute_category_boost(r.memory.tags)

            # Importance weight
            importance = r.memory.importance

            # Combine scores
            total_boost = anchor_boost + category_boost
            r.score = base_score * (1.0 + total_boost) * (0.5 + 0.5 * importance)

            r.breakdown = {
                "base_similarity": base_score,
                "metric_adjustment": 0.0,
                "curvature_boost": 0.0,
                "lambda_boost": total_boost,
                "importance_weight": importance,
            }

        return candidates

    def _find_store_index(self, memory_id: str) -> int | None:
        """Find the index of a memory in the store by ID."""
        for i, mem in enumerate(self.store.memories):
            if mem.id == memory_id:
                return i
        return None

    def _slerp(
        self, v0: np.ndarray, v1: np.ndarray, t: float
    ) -> np.ndarray:
        """Spherical linear interpolation between two unit vectors."""
        dot = np.clip(np.dot(v0, v1), -1.0, 1.0)
        omega = np.arccos(dot)
        if abs(omega) < 1e-8:
            result = (1 - t) * v0 + t * v1
        else:
            result = (
                np.sin((1 - t) * omega) / np.sin(omega) * v0
                + np.sin(t * omega) / np.sin(omega) * v1
            )
        norm = np.linalg.norm(result)
        if norm > 1e-8:
            result = result / norm
        return result
