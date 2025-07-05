# CLAUDE.md — AI Context for Tenso-Metric

This file gives AI assistants the context needed to work on this codebase without reading everything from scratch.

## What this is

Tenso-Metric is a memory retrieval research project. It maps the structure of Einstein's Field Equations onto RAG retrieval geometry. The core idea: standard cosine RAG is flat Euclidean space. Tenso-Metric warps that space using conversation context, learned feedback, and persistent knowledge anchors.

```
G_μν + Λg_μν = (8πG/c⁴) T_μν

G_μν  → CurvatureLayer     (conversation context warps the query)
g_μν  → MetricLayer        (similarity evolves from contrastive feedback)
Λg_μν → LambdaLayer        (persistent rules encoded as geometry, not tokens)
T_μν  → StressEnergyLayer  (importance scoring: recency, role, density, markers)
```

## Tech Stack

- Python 3.13 (required — uses `x | y` type unions without `from __future__` in types.py)
- NumPy for all math — no FAISS, no vector DB. Brute-force dot product on `(N, 768)` matrix.
- Ollama for embeddings (nomic-embed-text, 768d) and LLM chat
- FastAPI + uvicorn for the REST API
- Click + Rich for the CLI
- Conda environment named `tensor-memory`

## Module Map

```
tensor_memory/
  types.py           # Memory, RetrievalResult, Feedback, CompactionResult, EngineConfig
  embeddings.py      # OllamaEmbedder — async, SHA256 cache, 10-concurrent batch
  store.py           # VectorStore — numpy matrix, brute-force, save/load as .npy + .json
  metric.py          # MetricLayer — M = I + L @ L^T, contrastive triplet updates
  curvature.py       # CurvatureLayer — weighted covariance SVD of context embeddings
  lambda_layer.py    # LambdaLayer — anchors + category biases + I+UV^T projection
  stress_energy.py   # StressEnergyLayer — importance scoring for messages and memories
  geodesic.py        # GeodesicRetriever — momentum-based multi-hop walk
  compaction.py      # ContextCompactor — importance-threshold partitioning
  auto_tagger.py     # extract_tags() + detect_lambda_intent() — pure Python, no ML
  llm.py             # OllamaLLM — async chat with auto-model detection and streaming
  engine.py          # TensoMetricEngine — orchestrates the full pipeline

api/
  server.py          # FastAPI app, lifespan init, static files
  routes.py          # 11 endpoints: memories, query, compare, feedback, rules, metrics, umap
  chat.py            # 6 endpoints: chat, feedback, sessions, models, metrics history

cli/
  main.py            # Click CLI: add, query, feedback, bench, demo, serve, status, rule

benchmarks/
  run_benchmarks.py  # 6-benchmark harness with scipy t-tests
  eval_harness.py    # Automated proof-of-concept eval (the one that produced the published numbers)
  generate_data.py   # Synthetic data generator: 5050 memories, 420 queries, 200 triplets
```

## Key Design Decisions

**No vector DB.** The store is a plain NumPy matrix. At < 50K vectors, brute-force dot product is fast enough. The UMAP endpoint is the bottleneck, not retrieval.

**Metric parameterized as M = I + L @ L^T.** L starts at zeros so the initial metric is pure Euclidean. The low-rank form means we never materialize the full `(768, 768)` matrix.

**Saddle-point escape in metric.update().** When L is near zero, gradients vanish. The code seeds up to 4 columns of L with a scaled contrastive direction to break symmetry.

**Lambda layer has three mechanisms.** (1) Gaussian concept anchors boost memories near an embedded rule. (2) Per-tag category biases add a flat score bonus. (3) An `I + UV^T` query projection rotates queries toward encoded skills. All three operate at retrieval time — they don't add tokens to context.

**Curvature gates on coherence.** `CurvatureLayer.should_warp()` only activates warping if the average pairwise cosine similarity of context embeddings exceeds 0.3. Incoherent context doesn't warp.

**State persistence.** `engine.save_state(path)` writes: `store_embeddings.npy`, `store.json`, `metric.npz`, `lambda.json` (+ `lambda.npz` if projections exist), `embed_cache.pkl`, `engine_config.json`. The server loads state on startup from `data/state/`.

**Conda, not pip directly.** The environment is `tensor-memory`. Run things via `conda run -n tensor-memory python ...` or activate first.

## Common Commands

```bash
# Run the server (loads state from data/state/ automatically)
./run-source-linux.sh serve

# Run tests
./run-source-linux.sh test

# Run benchmarks (requires generated data)
./run-source-linux.sh generate
./run-source-linux.sh bench

# CLI
conda run -n tensor-memory tensor-memory add "some text"
conda run -n tensor-memory tensor-memory query "some query"
conda run -n tensor-memory tensor-memory status
```

## Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `TENSO_MODEL` | `nomic-embed-text` | Ollama embedding model |
| `TENSO_CHAT_MODEL` | auto-detect | Ollama LLM for chat |
| `OLLAMA_URL` | `http://localhost:11434` | Ollama server URL |
| `TENSO_STATE_DIR` | `data/state` (relative to project) | Where state is persisted |

## Validated Results (from eval_harness.py)

- Full pipeline Recall@10: 0.1400 vs baseline 0.1214 (+15.3%, p=0.0046)
- Learned metric alone: +14.2% Recall@10 (p=0.0018)
- Training convergence: 34.9% loss reduction over 1000 rounds
- Latency: 12.1ms median (target < 50ms)
- Results file: `results/eval_harness_results.json`

## Test Coverage

87 unit tests across 9 test modules (as of v0.3.0), growing to 106 after chat integration. Run with `pytest tests/ -v --cov=tensor_memory`.

## Paper

There's a research paper in progress at `paper/tensor-memory-paper.md` and `paper/sections/`. The math formalization covers Fisher-Rao metric connections. Target venue: NeurIPS 2026 Workshop on Memory in AI Systems.

## Package Name Confusion

The PyPI package name is `tenso-metric` (in `pyproject.toml`). The Python module is `tensor_memory`. Both refer to the same thing. The CLI entry point is `tensor-memory` (calls `cli.main:cli`).
