# Learnings

Things that surprised us, gotchas, and lessons from building this.

## The Saddle-Point Problem Nearly Killed the Metric Layer

The metric is parameterized as `M = I + L @ L^T`. When L starts at zeros (pure Euclidean), the gradient is also zero — you're at a saddle point and the optimizer just sits there. First sign: 50 feedback rounds with zero improvement.

Fix: when gradient norm < 1e-8, seed up to 4 columns of L with the contrastive direction at 10x learning rate. This breaks symmetry and gets L moving. Without this, the metric is permanently Euclidean regardless of feedback.

The triplet margin also matters. Starting with 0.2 was too small — the metric declared things "close enough" too early. Raising to 0.5 fixed convergence.

## Curvature Gating Was Necessary, Not Optional

Early versions warped every query with context. On incoherent context (e.g., mixing Python, cooking, and music in the same conversation), warping actively hurt precision. Adding the coherence gate at 0.3 (average pairwise cosine similarity) fixed this.

The gate also made the system more predictable. You can check `engine.curvature.coherence_score()` to understand why warping is or isn't active.

## Lambda Improves Recall but Can Hurt MRR

After encoding 15 Lambda rules in the eval harness, Recall@10 improved but MRR went slightly negative. The Gaussian boost radius (0.3 default) is broad enough to pull irrelevant memories up in rank even when the exact match is already rank 1.

The boost calibration problem: high boost (0.20+) risks flooding the top results with anything near the anchor. Low boost (0.05) has no effect. Haven't found the right formula yet.

## Geodesic Search: The Quality Gate is Critical

Without the quality gate, geodesic search collects noise at hop 2 and 3 that degrades the final ranking. Hop-0 results set a quality floor; subsequent hops are filtered to >= 50% of that floor's average score.

Also: on untrained metrics, geodesic search is worse than single-hop. The momentum walk amplifies metric errors. Train the metric first, then run geodesic.

## The Embedding Cache Matters More Than Expected

Initial runs without a warm cache: 60-100ms per query (Ollama round-trip). With cache: 12ms median. The cache is the difference between a usable system and an unusable one for interactive use.

SHA256 on the text string is a good cache key — same text always gets the same embedding from the same model. The cache survives server restarts.

## Pickle for Cache Is a Liability

The embedding cache uses `pickle` for persistence. It works, but pickle is unsafe to deserialize from untrusted sources and isn't portable across Python versions. Should migrate to a format like `numpy.savez` + a JSON index. Documented in `SECURITY.md`.

## nomic-embed-text Produces L2-Normalized Vectors

The embeddings from Ollama are already close to unit norm, but not exactly. `OllamaEmbedder.embed()` normalizes them explicitly. This is why cosine similarity reduces to dot product — `(N, 768) @ (768,)` — without any overhead.

## Python 3.13 and Type Unions

Using `x | y` type union syntax (e.g., `np.ndarray | None`) without `from __future__ import annotations` requires Python 3.13. This isn't obvious until you try to run on 3.12 and get a `TypeError` at class definition time, not at type-checking time.

## StaticFiles Ordering in FastAPI

If you mount `StaticFiles` before registering the `/` route, the root path gets swallowed by the static file handler. The order matters: register all routes first, then `app.mount()`. In this codebase, the lifespan handles engine init and routes are registered via `include_router`, so the order is fine — but it was a headache during initial setup.

## Benchmarks Need Enough Samples for t-tests to Be Meaningful

Early benchmarks with 20 queries looked promising (+8% recall) but had p > 0.1. The eval harness uses 80 evaluation queries and 1000 feedback rounds to get statistically meaningful results. With 20 queries, the variance is too high.

## The UMAP Endpoint Needs a Cache

UMAP on 5000+ vectors takes 2-5 seconds. Without caching, every dashboard reload triggered a full recompute. Added a store-hash cache (`_umap_cache` in `routes.py`) that invalidates when new memories are added. Now it's instant on subsequent loads.

## State Save Is Not Atomic

The server saves state file-by-file on shutdown. If killed mid-save (SIGKILL, power loss), you can end up with a partial state — `store.json` updated but `store_embeddings.npy` from the previous session. The two must stay in sync. Backup state before major changes.
