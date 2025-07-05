# Product Requirements

## What This Is

A research prototype implementing Einstein Field Equation-inspired memory retrieval for AI agents. It replaces flat cosine similarity with adaptive, learnable geometry that incorporates conversation context, user feedback, and persistent knowledge encoding.

## The Problem

Standard RAG does flat cosine similarity. It has three fundamental limitations:

1. **Blind to context.** The same query returns the same results regardless of what you're working on or what the conversation is about.
2. **Can't learn from feedback.** User corrections don't improve future retrievals. The distance function is fixed at cosine similarity forever.
3. **Persistent knowledge wastes tokens.** Any standing preferences, rules, or domain knowledge must be re-stated in every prompt, burning context window.

## The Approach

Map the Einstein Field Equations onto retrieval geometry:

```
G_μν + Λg_μν = (8πG/c⁴) T_μν
```

| EFE Term | Layer | What It Does |
|---|---|---|
| G_μν | CurvatureLayer | Conversation warp — context shifts what's relevant |
| g_μν | MetricLayer | Learned similarity — feedback reshapes distances |
| Λg_μν | LambdaLayer | Persistent knowledge — rules encoded as geometry |
| T_μν | StressEnergyLayer | Importance — recency, role, density, markers |

Plus geodesic retrieval: multi-hop walk through curved space to find connections that direct similarity misses.

## The Novel Contribution

The Lambda layer has no published precedent. It encodes persistent knowledge (user preferences, domain rules, standing instructions) directly into the retrieval function as geometric deformations of embedding space. This is fundamentally different from prepending instructions as context tokens — it consumes zero tokens and scales indefinitely.

## Target Users

- AI/ML researchers studying retrieval-augmented generation and memory systems
- Developers building long-running AI agents that need persistent context without token overhead
- Anyone studying the connection between differential geometry and information retrieval

## Feature Requirements

**Must have (achieved):**
- Statistically significant recall improvement over cosine baseline (achieved: +15.3% Recall@10, p=0.0046)
- Sub-50ms retrieval latency (achieved: 12.1ms median)
- Persistent state across server restarts
- REST API for integration with any LLM
- Web dashboard for interactive exploration

**Nice to have:**
- UMAP visualization of the memory space
- A/B comparison view (tensor vs cosine)
- Memory-augmented LLM chat interface (implemented in v0.3.0)

## Non-Goals

- Not a production vector database — target scale is < 50K vectors
- Not a drop-in RAG replacement — this is a research prototype exploring new geometry
- No GPU requirement — intentionally CPU-only with NumPy for reproducibility
- No multi-user isolation — designed for single-user research use

## Success Criteria

All three criteria were validated by `benchmarks/eval_harness.py`:

1. **Recall improvement:** Full pipeline Recall@10 >= 10% better than cosine baseline with p < 0.05. **Achieved: +15.3%, p=0.0046.**
2. **Latency:** Median query time < 50ms (excluding embedding, which is cached). **Achieved: 12.1ms median.**
3. **Publishable results:** Novel contribution documented, benchmarks reproducible. **In progress: paper at `paper/tensor-memory-paper.md`, target NeurIPS 2026 Workshop.**

## Open Research Questions

- Can the Lambda boost radius be automatically calibrated per-anchor to avoid MRR regression?
- Does curvature warping work better with a learnable coherence threshold?
- What's the scaling behavior past 100K vectors with geodesic retrieval?
- Can the Fisher-Rao metric connection be formalized rigorously? (Partial draft in `paper/sections/math-formalization.md`)
