# Architecture

## The Core Idea

Standard RAG does flat cosine similarity: embed query, find nearest neighbors. Tenso-Metric makes retrieval geometry adaptive. The system borrows the structure of Einstein's Field Equations:

```
G_μν + Λg_μν = (8πG/c⁴) T_μν
```

Each term maps to a retrieval layer:

| EFE Term | Layer | Role |
|---|---|---|
| G_μν (Ricci curvature) | CurvatureLayer | Conversation context warps the query |
| g_μν (metric tensor) | MetricLayer | Similarity function learned from feedback |
| Λg_μν (cosmological constant) | LambdaLayer | Persistent knowledge encoded as geometry |
| T_μν (stress-energy) | StressEnergyLayer | Multi-signal importance scoring |

## Query Pipeline

`engine.query()` executes in this order:

```
1. embed(query_text)          → 768-dim unit vector via Ollama
2. lambda.transform_query()   → I + UV^T rotation toward encoded skills
3. curvature.warp_query()     → push query toward dominant context direction
   (only fires if context coherence > 0.3)
4. store.search() or geodesic.retrieve()
   → brute-force dot product, or multi-hop walk
5. lambda anchor boosts       → Gaussian attractor score multipliers
6. importance weighting       → score *= 0.5 + 0.5 * memory.importance
7. sort descending, return top_k
```

## Layer Details

### VectorStore (`store.py`)

NumPy-backed. Embeddings in a contiguous `(N, 768)` float32 matrix. Search is `embeddings @ query` (dot product on unit-normalized vectors = cosine similarity). Partial sort via `np.argpartition` for O(N) instead of O(N log N). No FAISS, no external vector DB.

Persistence: two files per store — `store_embeddings.npy` (the matrix) and `store.json` (metadata list).

### MetricLayer (`metric.py`)

Parameterizes the similarity function as Mahalanobis distance under `M = I + L @ L^T`, where L is `(768, 16)`. This form:
- Starts as pure Euclidean when L = 0
- Never materializes the full `(768, 768)` matrix
- Updates via contrastive triplets: (anchor, positive, negative)

Update rule: gradient descent on `max(0, d_pos - d_neg + 0.5)`. When L is near zero, gradients vanish (saddle point). The code escapes by seeding up to 4 columns of L with the contrastive direction at 10x learning rate.

SVD compression available via `metric.compress()` to prune columns below significance threshold.

### CurvatureLayer (`curvature.py`)

Takes the last N context messages (embedded), computes their importance-weighted covariance, decomposes it with truncated SVD, and extracts the top-k principal directions.

Warping: `q' = q + strength * sum_k(w_k * (q · v_k) * v_k)`, then re-normalize. The warp strength defaults to 0.1.

Coherence gate: `should_warp()` checks if average pairwise cosine similarity of context embeddings exceeds 0.3. If context is incoherent, no warp is applied.

### LambdaLayer (`lambda_layer.py`)

Three independent mechanisms:

**Concept anchors:** Each anchor is `(center_embedding, radius, boost_factor)`. At retrieval, each candidate memory gets a score boost: `boost * exp(-||e - center||^2 / (2 * radius^2))`. Rules like "prefer Python for scripting" are encoded as anchors.

**Category biases:** Per-tag additive multipliers. Set via `lambda.set_category_bias("security", 0.2)` to boost all memories tagged `security`.

**Query projection:** `q' = q + U @ (V^T @ q)`, then normalize. Each `encode_skill()` call adds one column to U and V. This rotates queries that align with a skill's keyword direction toward the skill embedding.

The Lambda layer consumes zero context tokens. Knowledge lives in the geometry.

### StressEnergyLayer (`stress_energy.py`)

Importance scores are a weighted sum of five signals:

| Signal | Weight | Description |
|---|---|---|
| Recency | 0.35 | Exponential decay with configurable half-life (default 10 turns) |
| Role | 0.20 | user=1.0, assistant=0.7, system=0.3 |
| Semantic density | 0.20 | Unique-word ratio |
| Explicit markers | 0.15 | Binary: contains "error", "critical", "important", "?", etc. |
| Length | 0.10 | Capped linear ramp, max at 500 chars |

Scores are normalized to [0, 1] by dividing by the max in the batch.

### GeodesicRetriever (`geodesic.py`)

Multi-hop iterative search. At each hop:
1. Retrieve `beam_width * 2` candidates at current position (curvature-warped)
2. Filter already-seen IDs
3. Apply lambda boosts + importance weighting
4. Compute weighted centroid of top-beam_width results
5. Update momentum: `m = 0.7 * m_prev + 0.3 * (current - prev_position)`
6. New position: `0.4 * centroid + 0.4 * current + 0.2 * momentum`
7. Re-normalize, continue

Quality gate: hop-N results scoring below `0.5 * hop-0 average` are dropped.
Early termination: if overlap with previous hop exceeds 80%, stop.

Default: 3 hops, beam width 5.

### ContextCompactor (`compaction.py`)

Partitions messages by importance into three tiers:
- Core (>= 0.6): kept verbatim
- Horizon (0.3-0.6): compressed to summaries by grouping by role in chunks of 5
- Archived (< 0.3): dropped, IDs returned for future geodesic retrieval

The compactor fires when `current_tokens > max_tokens * 0.75` (configurable threshold).

### TensoMetricEngine (`engine.py`)

Orchestrator. Creates and wires all 8 layers. Manages:
- Context state (conversation messages + their embeddings)
- Ablation flags for benchmarking (disable any layer via `set_ablation()`)
- Query/feedback/stats tracking
- State serialization to disk

The engine is created once on server startup and kept in `app.state.engine`. The CLI creates a fresh engine per command and loads persisted state.

## API Layer

FastAPI app in `api/server.py`. Routes split into:
- `api/routes.py` — memory and retrieval endpoints
- `api/chat.py` — LLM chat, sessions, metrics history

Engine lives in `app.state.engine`. LLM client in `app.state.llm`. Sessions dict in `app.state.chat_sessions`.

## State Persistence

```
data/state/
  store.json              # Memory metadata (text, tags, importance, source, timestamp)
  store_embeddings.npy    # Embedding matrix (N, 768) float32
  metric.npz              # L matrix + training stats
  lambda.json             # Anchors + category biases + projection config
  lambda.npz              # U/V matrices (only if skills encoded)
  embed_cache.pkl         # SHA256 -> embedding (pickle)
  engine_config.json      # Config + stats snapshot
```

Server saves state on clean shutdown via lifespan context manager. State is loaded on startup if `data/state/` exists.

## Data Flow Diagram

```
User/Agent
    |
    v
POST /api/chat or /api/query
    |
    v
TensoMetricEngine.query(text, context)
    |
    +-- OllamaEmbedder.embed(text)          → Ollama :11434 /api/embeddings
    |       |
    |       v (768-dim float32 unit vector)
    |
    +-- LambdaLayer.transform_query()       → rotate via I+UV^T
    |
    +-- CurvatureLayer.warp_query()         → push toward context direction
    |       (only if coherence > 0.3)
    |
    +-- GeodesicRetriever.retrieve()        → 3-hop momentum walk
    |    or VectorStore.search()            → direct dot product
    |
    +-- LambdaLayer: anchor boosts          → Gaussian attractor multipliers
    +-- StressEnergyLayer: importance       → score *= 0.5 + 0.5 * imp
    |
    v
list[RetrievalResult] with breakdown dict
```
