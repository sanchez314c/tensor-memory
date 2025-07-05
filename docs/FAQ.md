# FAQ

## What's the actual difference from regular RAG?

Standard cosine RAG picks the nearest neighbors in a fixed Euclidean space. It doesn't know about the current conversation, doesn't learn from your feedback, and can't encode standing preferences without filling context tokens with instructions.

Tenso-Metric adds four things on top of cosine RAG:
1. The similarity function itself learns from feedback (MetricLayer). After 50 contrastive feedback rounds, recall measurably improves.
2. The current conversation context warps the query toward the dominant topic (CurvatureLayer). Asking about Python while in a Python conversation retrieves more Python-relevant results.
3. Persistent rules are encoded as geometry (LambdaLayer), not prompt tokens. "Always prefer security considerations" becomes a Gaussian attractor in embedding space.
4. Multi-hop geodesic search finds cross-topic connections that direct nearest-neighbor misses.

## Do I need a GPU?

No. All the math runs on CPU with NumPy. The embedding model runs through Ollama, which handles its own hardware. With nomic-embed-text, embedding takes ~10-20ms per call on CPU (cached after first use).

## Why not FAISS?

At under 50K vectors, brute-force dot product on a `(N, 768)` float32 matrix is faster to query than FAISS overhead. The benchmark shows 12ms median latency. FAISS adds complexity and a dependency without measurable benefit at this scale.

If you need to scale past 50K vectors, `VectorStore.search()` is the only class you need to replace. Everything else stays the same.

## How does the metric layer actually learn?

It parameterizes the distance function as `M = I + L @ L^T` where L is `(768, 16)`. When L = 0, this is pure Euclidean distance (cosine similarity on unit vectors). Each contrastive feedback call adjusts L so that good results are pulled closer to the query and bad results are pushed away.

The math: gradient descent on `max(0, d_pos - d_neg + 0.5)` where `d_pos` is distance from query to positive example and `d_neg` is distance to negative. The gradient is a rank-1 outer product in (768, 16) space.

Cold start problem: when L is all zeros, gradients are zero too (saddle point). The code escapes by seeding up to 4 columns with a scaled contrastive direction at 10x learning rate.

## Why does the Lambda layer not need context tokens?

Rules are embedded once, then stored as concept anchors (center vector, radius, boost strength). At retrieval time, each candidate memory is scored against all anchors via a Gaussian kernel: `boost * exp(-||e - center||^2 / (2 * r^2))`. This scoring happens in vector math, not the LLM's attention mechanism. No tokens consumed.

## What's the curvature coherence gate?

Before warping a query, the CurvatureLayer checks if the context messages are topically coherent. If the average pairwise cosine similarity of context embeddings is below 0.3, warping is skipped. This prevents incoherent context from randomly distorting retrieval.

## How does geodesic search differ from multi-query RAG?

Multi-query RAG generates multiple phrasings of the same question and unions the results. Geodesic search physically walks through embedding space. It starts at the query position, retrieves nearby memories, computes a weighted centroid, moves to a new position with momentum, and retrieves again. This finds memories that are semantically downstream of the query even when they're not directly adjacent.

## Does the embedding cache survive server restarts?

Yes. `embed_cache.pkl` is saved with state and reloaded on startup. Repeated embeds of the same text are free.

## What's the paper about?

It draws a formal connection between the Fisher-Rao information metric on statistical manifolds and the Mahalanobis distance used in the MetricLayer. The Lambda layer's persistence mechanism has no published precedent — encoding knowledge into the retrieval function geometry rather than prepending it as context tokens. Target: NeurIPS 2026 Workshop on Memory in AI Systems.

## What's the package named?

The PyPI package is `tenso-metric`. The Python module is `tensor_memory`. The CLI command is `tensor-memory`. All the same thing.

## Can I use an embedding model other than nomic-embed-text?

Yes, but you need to update `EngineConfig.dim` to match. The 768 dimension is hardcoded in `EngineConfig` defaults but configurable. Changing embedding models invalidates existing state (different vector space).

## What happens if Ollama is down?

The server starts and loads existing state fine. Any operation that requires embedding (add_memory, query) will fail with a ConnectionError. The cache is checked first — if the text was previously embedded, it returns from cache without hitting Ollama.
