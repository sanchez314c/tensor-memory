# API Reference

The server runs on port 8765. Base URL: `http://localhost:8765`

Interactive docs: http://localhost:8765/docs (FastAPI's Swagger UI)

## Memory Endpoints

### POST /api/memories

Store a memory in the vector store.

**Request:**
```json
{
  "text": "Python decorators are syntactic sugar for higher-order functions",
  "tags": ["python", "programming"],
  "source": "user",
  "metadata": {}
}
```

`tags`, `source`, and `metadata` are optional.

**Response:**
```json
{
  "id": "3a1b2c4d5e6f",
  "text": "Python decorators are...",
  "importance": 0.42,
  "tags": ["python", "programming"]
}
```

The `importance` score is computed by `StressEnergyLayer.compute_memory_importance()` from the text content and tags.

---

### POST /api/memories/batch

Add multiple memories in one call. More efficient than N individual POSTs because it batches the embedding calls with concurrency=10.

**Request:**
```json
{
  "texts": ["first memory", "second memory"],
  "tags": [["tag1"], ["tag2"]]
}
```

`tags` is optional (parallel list to `texts`).

**Response:**
```json
{
  "count": 2,
  "ids": ["abc123", "def456"]
}
```

---

### GET /api/memories/{memory_id}

Get a specific memory by ID.

**Response:**
```json
{
  "id": "abc123",
  "text": "...",
  "importance": 0.55,
  "tags": ["python"],
  "source": "user",
  "metadata": {},
  "timestamp": 1741600000.0
}
```

Returns 404 if not found.

---

## Query Endpoints

### POST /api/query

Retrieve memories using the full pipeline (metric + curvature + lambda + geodesic + importance).

**Request:**
```json
{
  "text": "how do decorators work",
  "context": ["previous message 1", "previous message 2"],
  "use_geodesic": true,
  "hops": 3,
  "top_k": 10
}
```

All fields except `text` are optional.

- `context`: List of recent messages fed to the CurvatureLayer. Warping only fires if their average pairwise cosine similarity > 0.3.
- `use_geodesic`: Defaults to `true` (controlled by `EngineConfig.geodesic_max_hops`).
- `hops`: Override the geodesic hop count.
- `top_k`: Number of results (default 10).

**Response:**
```json
{
  "results": [
    {
      "id": "abc123",
      "text": "...",
      "score": 0.847,
      "breakdown": {
        "base_similarity": 0.72,
        "metric_adjustment": 0.0,
        "curvature_boost": 0.0,
        "lambda_boost": 0.05,
        "importance_weight": 0.65
      },
      "hop": 0,
      "tags": ["python"]
    }
  ],
  "query_time_ms": 12.3,
  "stats": { ... }
}
```

The `breakdown` dict shows how much each layer contributed to the final score. `hop` is which geodesic hop found this result (0 = direct retrieval).

---

### POST /api/query/compare

Run both the tensor pipeline and plain cosine baseline and return both sets of results.

**Request:**
```json
{
  "text": "how do decorators work",
  "context": ["..."],
  "top_k": 10
}
```

**Response:**
```json
{
  "baseline": [ ... ],
  "tenso_metric": [ ... ],
  "improvement": {
    "recall_diff": 0.3,
    "avg_score_diff": 0.042
  }
}
```

`recall_diff` is the fraction of tensor results not present in the baseline (new discoveries). `avg_score_diff` is the absolute difference in average scores.

---

## Feedback Endpoint

### POST /api/feedback

Submit contrastive feedback to train the MetricLayer.

**Request:**
```json
{
  "query": "how do decorators work",
  "good_ids": ["abc123"],
  "bad_ids": ["def456", "ghi789"]
}
```

Both lists must be non-empty. Each `(good_id, bad_id)` pair generates one triplet update. The metric tensor L is updated via gradient descent to make `good_id` closer and `bad_id` farther from the query embedding.

**Response:**
```json
{
  "loss": 0.2341,
  "metric_steps": 42
}
```

`loss` is the average triplet loss across all generated pairs. After enough feedback rounds (~50-100), recall measurably improves. The published results used 1000 rounds.

---

## Rules Endpoint

### POST /api/rules

Encode a persistent rule as a Lambda concept anchor. The rule is embedded and stored as a Gaussian attractor. Memories near that embedding get a score boost at retrieval time.

**Request:**
```json
{
  "text": "Always prefer Python for scripting tasks",
  "boost": 0.15
}
```

`boost` defaults to 0.15. Higher values create stronger preference.

**Response:**
```json
{
  "status": "encoded",
  "anchor_count": 3
}
```

---

## System Endpoints

### GET /api/health

```json
{
  "status": "ok",
  "memory_count": 142,
  "version": "0.1.0"
}
```

### GET /api/metrics

Returns the full engine stats dict:

```json
{
  "memory_count": 142,
  "query_count": 87,
  "feedback_count": 12,
  "metric_training_steps": 48,
  "metric_avg_loss": 0.38,
  "lambda_stats": {
    "anchor_count": 3,
    "category_count": 0,
    "projection_rank": 8,
    "active_projections": 0,
    "dim": 768
  },
  "curvature_active": true,
  "curvature_coherence": 0.41,
  "cache_stats": { "hits": 210, "misses": 142 },
  "avg_query_time_ms": 12.1,
  "ablation": {
    "metric": true,
    "curvature": true,
    "lambda": true,
    "geodesic": true,
    "importance": true
  }
}
```

### GET /api/umap

2D projection of the embedding space using UMAP. Result is cached by store hash (invalidated when new memories are added).

**Response:**
```json
{
  "points": [
    {
      "x": 3.14,
      "y": -1.2,
      "id": "abc123",
      "text_preview": "Python decorators...",
      "topic": "python",
      "importance": 0.65
    }
  ],
  "query_point": null
}
```

UMAP requires at least 2 samples. Returns empty if store is empty or has 1 memory.

### POST /api/compact

Run context compaction on a message list. Returns core messages (kept), horizon summaries (compressed), and archived IDs (dropped).

**Request:**
```json
{
  "messages": [
    {"role": "user", "content": "...", "turn": 0},
    {"role": "assistant", "content": "...", "turn": 1}
  ],
  "token_budget": 32000
}
```

`token_budget` is optional. If provided, overrides `EngineConfig.compaction_max_tokens` for this call.

---

## Chat Endpoints

### POST /api/chat

Memory-augmented LLM conversation.

**Request:**
```json
{
  "message": "How do I handle database connections in Python?",
  "session_id": "my-session-01",
  "ab_mode": false,
  "model": null
}
```

- `session_id`: Optional. Auto-generated if not provided.
- `ab_mode`: If true, also runs baseline cosine retrieval and returns both.
- `model`: Ollama model name override. Auto-detects if null.

**Response:**
```json
{
  "response": "For database connections in Python...",
  "session_id": "my-session-01",
  "turn": 3,
  "retrieval": [ ... ],
  "baseline": null,
  "lambda_event": null,
  "stats": { ... }
}
```

`lambda_event` is non-null if the message contained a lambda-worthy statement ("remember that...", "always...", etc.) that was auto-encoded.

---

### POST /api/chat/feedback

Train the metric layer from a chat session.

**Request:**
```json
{
  "session_id": "my-session-01",
  "query_text": "database connections",
  "good_ids": ["abc123"],
  "bad_ids": ["def456"]
}
```

---

### GET /api/chat/sessions/{session_id}

Get message history for a session.

### DELETE /api/chat/sessions/{session_id}

Clear a session's message history.

### GET /api/models

List all Ollama models available on the connected server.

### GET /api/metrics/history

Return the last N metrics snapshots captured during chat turns. Query param `limit` (1-500, default 100).
