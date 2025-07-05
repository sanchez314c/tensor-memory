"""
Tenso-Metric Benchmark Harness — A/B hypothesis testing.

Runs controlled experiments comparing standard cosine RAG against
the full Tenso-Metric pipeline with statistical rigor.

Benchmarks:
1. Learned metric vs cosine (recall@5)
2. Curvature on vs off (precision@5)
3. Lambda bias comparison
4. Geodesic chain recall
5. Full ablation study
6. Latency profiling
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path

import numpy as np
from scipy import stats


from tensor_memory.engine import TensoMetricEngine
from tensor_memory.types import EngineConfig


class _NumpyEncoder(json.JSONEncoder):
    """Handle numpy types that the stdlib encoder rejects."""

    def default(self, o):
        if isinstance(o, (np.bool_,)):
            return bool(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return super().default(o)


DATA_DIR = Path(__file__).parent.parent / "data"
RESULTS_DIR = Path(__file__).parent.parent / "results"


def load_benchmark_data() -> dict:
    """Load generated benchmark data from data/ directory."""
    memories = json.loads((DATA_DIR / "memories.json").read_text())
    queries = json.loads((DATA_DIR / "queries.json").read_text())
    triplets = json.loads((DATA_DIR / "triplets.json").read_text())
    return {"memories": memories, "queries": queries, "triplets": triplets}


def recall_at_k(retrieved_ids: list[str], relevant_ids: list[str], k: int = 5) -> float:
    """Fraction of relevant items found in top-k results."""
    if not relevant_ids:
        return 0.0
    retrieved_set = set(retrieved_ids[:k])
    relevant_set = set(relevant_ids)
    return len(retrieved_set & relevant_set) / len(relevant_set)


def precision_at_k(retrieved_ids: list[str], relevant_ids: list[str], k: int = 5) -> float:
    """Fraction of top-k results that are relevant."""
    if k == 0:
        return 0.0
    retrieved_set = set(retrieved_ids[:k])
    relevant_set = set(relevant_ids)
    return len(retrieved_set & relevant_set) / k


async def ingest_memories(engine: TensoMetricEngine, memories: list[dict]) -> None:
    """Batch ingest all benchmark memories."""
    texts = [m["text"] for m in memories]
    tags_list = [m.get("tags", []) for m in memories]

    batch_size = 50
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i : i + batch_size]
        batch_tags = tags_list[i : i + batch_size]
        await engine.add_memories_batch(batch_texts, tags_list=batch_tags, source="benchmark")

    # Map generated IDs back to benchmark IDs
    for i, mem in enumerate(memories):
        if i < len(engine.store.memories):
            engine.store.memories[i].id = mem["id"]


async def benchmark_1_metric_vs_cosine(
    engine: TensoMetricEngine,
    data: dict,
    feedback_rounds: int = 50,
    k: int = 5,
) -> dict:
    """
    Hypothesis 1: Learned metric improves recall@5 over cosine after feedback.

    Method:
    1. Measure baseline recall@5 with cosine similarity
    2. Train metric with contrastive feedback from triplets
    3. Measure recall@5 with learned metric
    4. Compare with paired t-test
    """
    queries = [q for q in data["queries"] if not q.get("is_bridge", False)]
    triplets = data["triplets"]

    # Phase 1: Baseline (cosine only)
    engine.set_ablation(metric=False, curvature=False, lambda_=False, geodesic=False, importance=False)
    baseline_recalls = []
    for q in queries:
        results = await engine.query(q["text"], use_geodesic=False, top_k=k)
        retrieved_ids = [r.memory.id for r in results]
        baseline_recalls.append(recall_at_k(retrieved_ids, q["relevant_ids"], k))

    # Phase 2: Train metric with triplets
    engine.set_ablation(metric=True, curvature=False, lambda_=False, geodesic=False, importance=False)
    training_losses = []
    for round_num in range(min(feedback_rounds, len(triplets))):
        t = triplets[round_num % len(triplets)]
        loss = await engine.feedback(t["query"], [t["positive_id"]], [t["negative_id"]])
        training_losses.append(loss)

    # Phase 3: Post-training recall
    metric_recalls = []
    for q in queries:
        results = await engine.query(q["text"], use_geodesic=False, top_k=k)
        retrieved_ids = [r.memory.id for r in results]
        metric_recalls.append(recall_at_k(retrieved_ids, q["relevant_ids"], k))

    # Statistical test
    baseline_arr = np.array(baseline_recalls)
    metric_arr = np.array(metric_recalls)
    t_stat, p_value = stats.ttest_rel(metric_arr, baseline_arr)

    improvement = (metric_arr.mean() - baseline_arr.mean()) / max(baseline_arr.mean(), 1e-8) * 100

    return {
        "name": "Learned Metric vs Cosine",
        "baseline_recall_mean": float(baseline_arr.mean()),
        "baseline_recall_std": float(baseline_arr.std()),
        "metric_recall_mean": float(metric_arr.mean()),
        "metric_recall_std": float(metric_arr.std()),
        "improvement_pct": float(improvement),
        "target_pct": 10.0,
        "passed": improvement >= 10.0,
        "t_statistic": float(t_stat),
        "p_value": float(p_value),
        "feedback_rounds": feedback_rounds,
        "training_losses": [float(l) for l in training_losses[-10:]],
    }


async def benchmark_2_curvature(
    engine: TensoMetricEngine,
    data: dict,
    k: int = 5,
) -> dict:
    """
    Hypothesis 2: Context curvature improves precision@5 on topic-specific queries.

    Method: Same queries, with and without curvature warping from topic context.
    """
    # Group queries by topic
    by_topic: dict[str, list[dict]] = {}
    for q in data["queries"]:
        if q.get("is_bridge"):
            continue
        topic = q.get("topic", "unknown")
        by_topic.setdefault(topic, []).append(q)

    # Get topic context: first 5 memories from each topic
    topic_contexts: dict[str, list[str]] = {}
    for m in data["memories"]:
        topic = m.get("topic", "unknown")
        if topic not in topic_contexts:
            topic_contexts[topic] = []
        if len(topic_contexts[topic]) < 5:
            topic_contexts[topic].append(m["text"])

    # Without curvature
    engine.set_ablation(metric=True, curvature=False, lambda_=False, geodesic=False, importance=False)
    no_curv_precisions = []
    for topic, queries in by_topic.items():
        for q in queries:
            results = await engine.query(q["text"], use_geodesic=False, top_k=k)
            retrieved_ids = [r.memory.id for r in results]
            no_curv_precisions.append(precision_at_k(retrieved_ids, q["relevant_ids"], k))

    # With curvature
    engine.set_ablation(metric=True, curvature=True, lambda_=False, geodesic=False, importance=False)
    curv_precisions = []
    for topic, queries in by_topic.items():
        context = topic_contexts.get(topic, [])
        for q in queries:
            results = await engine.query(q["text"], context=context, use_geodesic=False, top_k=k)
            retrieved_ids = [r.memory.id for r in results]
            curv_precisions.append(precision_at_k(retrieved_ids, q["relevant_ids"], k))

    no_curv = np.array(no_curv_precisions)
    curv = np.array(curv_precisions)
    t_stat, p_value = stats.ttest_rel(curv, no_curv)
    improvement = (curv.mean() - no_curv.mean()) / max(no_curv.mean(), 1e-8) * 100

    return {
        "name": "Curvature Warping",
        "no_curvature_precision_mean": float(no_curv.mean()),
        "curvature_precision_mean": float(curv.mean()),
        "improvement_pct": float(improvement),
        "target_pct": 15.0,
        "passed": improvement >= 15.0,
        "t_statistic": float(t_stat),
        "p_value": float(p_value),
    }


async def benchmark_3_lambda(
    engine: TensoMetricEngine,
    data: dict,
    k: int = 5,
) -> dict:
    """
    Benchmark 3: Lambda bias impact.

    Encode topic-specific rules as Lambda anchors, measure if retrieval
    for that topic improves.
    """
    # Pick one topic to boost: "python"
    target_topic = "python"

    # Without Lambda
    engine.set_ablation(metric=True, curvature=False, lambda_=False, geodesic=False, importance=True)
    no_lambda_scores = []
    target_queries = [q for q in data["queries"] if q.get("topic") == target_topic]

    for q in target_queries:
        results = await engine.query(q["text"], use_geodesic=False, top_k=k)
        retrieved_ids = [r.memory.id for r in results]
        no_lambda_scores.append(recall_at_k(retrieved_ids, q["relevant_ids"], k))

    # Encode Lambda rules for python
    python_rules = [
        "Python programming language best practices",
        "Python classes decorators async await",
        "Python type hints testing frameworks",
    ]
    for rule_text in python_rules:
        await engine.encode_rule_text(rule_text, boost=0.15)

    # With Lambda
    engine.set_ablation(metric=True, curvature=False, lambda_=True, geodesic=False, importance=True)
    lambda_scores = []
    for q in target_queries:
        results = await engine.query(q["text"], use_geodesic=False, top_k=k)
        retrieved_ids = [r.memory.id for r in results]
        lambda_scores.append(recall_at_k(retrieved_ids, q["relevant_ids"], k))

    no_lam = np.array(no_lambda_scores) if no_lambda_scores else np.array([0.0])
    lam = np.array(lambda_scores) if lambda_scores else np.array([0.0])

    improvement = (lam.mean() - no_lam.mean()) / max(no_lam.mean(), 1e-8) * 100

    return {
        "name": "Lambda Bias",
        "no_lambda_recall_mean": float(no_lam.mean()),
        "lambda_recall_mean": float(lam.mean()),
        "improvement_pct": float(improvement),
        "rules_encoded": len(python_rules),
        "target_topic": target_topic,
    }


async def benchmark_4_geodesic(
    engine: TensoMetricEngine,
    data: dict,
    k: int = 10,
) -> dict:
    """
    Benchmark 4: Geodesic multi-hop vs single-hop.

    Test bridge queries that span two topics — geodesic should find
    cross-topic connections that single-hop misses.
    """
    bridge_queries = [q for q in data["queries"] if q.get("is_bridge", False)]
    if not bridge_queries:
        return {"name": "Geodesic Chain Recall", "skipped": True, "reason": "No bridge queries"}

    # Single-hop
    engine.set_ablation(metric=True, curvature=True, lambda_=True, geodesic=False, importance=True)
    single_recalls = []
    for q in bridge_queries:
        results = await engine.query(q["text"], use_geodesic=False, top_k=k)
        retrieved_ids = [r.memory.id for r in results]
        single_recalls.append(recall_at_k(retrieved_ids, q["relevant_ids"], k))

    # Multi-hop geodesic
    engine.set_ablation(metric=True, curvature=True, lambda_=True, geodesic=True, importance=True)
    geodesic_recalls = []
    for q in bridge_queries:
        results = await engine.query(q["text"], use_geodesic=True, hops=3, top_k=k)
        retrieved_ids = [r.memory.id for r in results]
        geodesic_recalls.append(recall_at_k(retrieved_ids, q["relevant_ids"], k))

    single = np.array(single_recalls)
    geo = np.array(geodesic_recalls)

    return {
        "name": "Geodesic Chain Recall",
        "single_hop_recall_mean": float(single.mean()),
        "geodesic_recall_mean": float(geo.mean()),
        "improvement_pct": float(
            (geo.mean() - single.mean()) / max(single.mean(), 1e-8) * 100
        ),
        "bridge_queries_tested": len(bridge_queries),
    }


async def benchmark_5_ablation(
    engine: TensoMetricEngine,
    data: dict,
    k: int = 5,
) -> dict:
    """
    Benchmark 5: Ablation study — enable layers incrementally.

    Measure additive value of each layer.
    """
    queries = [q for q in data["queries"] if not q.get("is_bridge", False)][:100]
    topic_contexts = {}
    for m in data["memories"]:
        topic = m.get("topic", "unknown")
        if topic not in topic_contexts:
            topic_contexts[topic] = []
        if len(topic_contexts[topic]) < 5:
            topic_contexts[topic].append(m["text"])

    configs = [
        ("baseline", dict(metric=False, curvature=False, lambda_=False, geodesic=False, importance=False)),
        ("+metric", dict(metric=True, curvature=False, lambda_=False, geodesic=False, importance=False)),
        ("+curvature", dict(metric=True, curvature=True, lambda_=False, geodesic=False, importance=False)),
        ("+lambda", dict(metric=True, curvature=True, lambda_=True, geodesic=False, importance=False)),
        ("+importance", dict(metric=True, curvature=True, lambda_=True, geodesic=False, importance=True)),
        ("+geodesic (full)", dict(metric=True, curvature=True, lambda_=True, geodesic=True, importance=True)),
    ]

    ablation_results = {}
    for name, ablation_cfg in configs:
        engine.set_ablation(**ablation_cfg)
        recalls = []
        for q in queries:
            context = topic_contexts.get(q.get("topic", ""), [])
            use_geo = ablation_cfg.get("geodesic", False)
            results = await engine.query(
                q["text"],
                context=context if ablation_cfg.get("curvature") else None,
                use_geodesic=use_geo,
                top_k=k,
            )
            retrieved_ids = [r.memory.id for r in results]
            recalls.append(recall_at_k(retrieved_ids, q["relevant_ids"], k))

        ablation_results[name] = {
            "recall_mean": float(np.mean(recalls)),
            "recall_std": float(np.std(recalls)),
        }

    return {
        "name": "Ablation Study",
        "layers": ablation_results,
    }


async def benchmark_6_latency(
    engine: TensoMetricEngine,
    data: dict,
    trials: int = 100,
) -> dict:
    """
    Benchmark 6: Latency profiling.

    Target: < 50ms total pipeline overhead on top of embedding.
    """
    queries = [q for q in data["queries"] if not q.get("is_bridge")][:trials]
    engine.set_ablation(metric=True, curvature=True, lambda_=True, geodesic=True, importance=True)

    # Warm up embedding cache
    for q in queries[:10]:
        await engine.embedder.embed(q["text"])

    latencies = []
    for q in queries:
        start = time.perf_counter()
        await engine.query(q["text"], use_geodesic=True, top_k=10)
        elapsed = (time.perf_counter() - start) * 1000
        latencies.append(elapsed)

    lat = np.array(latencies)
    return {
        "name": "Latency Profiling",
        "mean_ms": float(lat.mean()),
        "median_ms": float(np.median(lat)),
        "p95_ms": float(np.percentile(lat, 95)),
        "p99_ms": float(np.percentile(lat, 99)),
        "max_ms": float(lat.max()),
        "target_ms": 50.0,
        "passed": float(np.median(lat)) < 50.0,
        "trials": len(latencies),
    }


async def run_all_benchmarks(
    feedback_rounds: int = 50,
    trials: int = 100,
) -> dict:
    """Run the complete benchmark suite."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  TENSO-METRIC BENCHMARK SUITE")
    print("=" * 60)

    # Load data
    print("\n[1/8] Loading benchmark data...")
    data = load_benchmark_data()
    print(f"  Memories: {len(data['memories'])}")
    print(f"  Queries: {len(data['queries'])}")
    print(f"  Triplets: {len(data['triplets'])}")

    # Initialize engine
    print("\n[2/8] Initializing engine and ingesting memories...")
    engine = TensoMetricEngine(EngineConfig())
    await ingest_memories(engine, data["memories"])
    print(f"  Store: {engine.store.count} memories")
    print(f"  Cache: {engine.embedder.cache_hits} hits, {engine.embedder.cache_misses} misses")

    all_results = {}

    # Benchmark 1
    print("\n[3/8] Benchmark 1: Learned Metric vs Cosine...")
    b1 = await benchmark_1_metric_vs_cosine(engine, data, feedback_rounds)
    all_results["metric_vs_cosine"] = b1
    print(f"  Baseline recall@5: {b1['baseline_recall_mean']:.4f}")
    print(f"  Metric recall@5:   {b1['metric_recall_mean']:.4f}")
    print(f"  Improvement: {b1['improvement_pct']:.1f}% (target: ≥10%)")
    print(f"  p-value: {b1['p_value']:.4f}")
    print(f"  {'PASSED' if b1['passed'] else 'FAILED'}")

    # Benchmark 2
    print("\n[4/8] Benchmark 2: Curvature Warping...")
    b2 = await benchmark_2_curvature(engine, data)
    all_results["curvature"] = b2
    print(f"  No curvature precision@5: {b2['no_curvature_precision_mean']:.4f}")
    print(f"  Curvature precision@5:    {b2['curvature_precision_mean']:.4f}")
    print(f"  Improvement: {b2['improvement_pct']:.1f}% (target: ≥15%)")
    print(f"  p-value: {b2['p_value']:.4f}")
    print(f"  {'PASSED' if b2['passed'] else 'FAILED'}")

    # Benchmark 3
    print("\n[5/8] Benchmark 3: Lambda Bias...")
    b3 = await benchmark_3_lambda(engine, data)
    all_results["lambda_bias"] = b3
    print(f"  No Lambda recall: {b3['no_lambda_recall_mean']:.4f}")
    print(f"  Lambda recall:    {b3['lambda_recall_mean']:.4f}")
    print(f"  Improvement: {b3['improvement_pct']:.1f}%")

    # Benchmark 4
    print("\n[6/8] Benchmark 4: Geodesic Chain Recall...")
    b4 = await benchmark_4_geodesic(engine, data)
    all_results["geodesic"] = b4
    if not b4.get("skipped"):
        print(f"  Single-hop recall: {b4['single_hop_recall_mean']:.4f}")
        print(f"  Geodesic recall:   {b4['geodesic_recall_mean']:.4f}")
        print(f"  Improvement: {b4['improvement_pct']:.1f}%")
    else:
        print(f"  Skipped: {b4.get('reason')}")

    # Benchmark 5
    print("\n[7/8] Benchmark 5: Ablation Study...")
    b5 = await benchmark_5_ablation(engine, data)
    all_results["ablation"] = b5
    for layer_name, layer_result in b5["layers"].items():
        print(f"  {layer_name:20s} recall@5: {layer_result['recall_mean']:.4f} ± {layer_result['recall_std']:.4f}")

    # Benchmark 6
    print(f"\n[8/8] Benchmark 6: Latency Profiling ({trials} trials)...")
    b6 = await benchmark_6_latency(engine, data, trials)
    all_results["latency"] = b6
    print(f"  Mean:   {b6['mean_ms']:.1f}ms")
    print(f"  Median: {b6['median_ms']:.1f}ms")
    print(f"  P95:    {b6['p95_ms']:.1f}ms")
    print(f"  P99:    {b6['p99_ms']:.1f}ms")
    print(f"  {'PASSED' if b6['passed'] else 'FAILED'} (target: <50ms median)")

    # Save results
    results_path = RESULTS_DIR / "benchmark_results.json"
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2, cls=_NumpyEncoder)
    print(f"\nResults saved to {results_path}")

    # Summary
    print("\n" + "=" * 60)
    print("  BENCHMARK SUMMARY")
    print("=" * 60)
    print(f"  Metric vs Cosine:  {'PASS' if b1['passed'] else 'FAIL'} ({b1['improvement_pct']:+.1f}%)")
    print(f"  Curvature Warping: {'PASS' if b2['passed'] else 'FAIL'} ({b2['improvement_pct']:+.1f}%)")
    print(f"  Lambda Bias:       {b3['improvement_pct']:+.1f}%")
    if not b4.get("skipped"):
        print(f"  Geodesic Chain:    {b4['improvement_pct']:+.1f}%")
    print(f"  Latency:           {'PASS' if b6['passed'] else 'FAIL'} ({b6['median_ms']:.1f}ms median)")
    print("=" * 60)

    return all_results


def main():
    """Entry point for benchmark runner."""
    import argparse

    parser = argparse.ArgumentParser(description="Tenso-Metric Benchmark Suite")
    parser.add_argument("--feedback-rounds", type=int, default=50)
    parser.add_argument("--trials", type=int, default=100)
    args = parser.parse_args()

    asyncio.run(run_all_benchmarks(
        feedback_rounds=args.feedback_rounds,
        trials=args.trials,
    ))


if __name__ == "__main__":
    main()
