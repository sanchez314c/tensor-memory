# Changelog -- Tenso-Metric

## [0.4.2] - 2026-04-05 -- Pipeline Audit & Code Quality

### Fixed
- `pyproject.toml` -- `dependencies` list was nested under `[project.urls]` instead of `[project]`, breaking editable installs
- `pyproject.toml` -- Relaxed `requires-python` from `>=3.13` to `>=3.12`
- `api/routes.py` -- All 8 exception handlers now chain causes with `raise ... from e` (B904)
- `api/routes.py` -- MD5 hash for UMAP cache key marked `usedforsecurity=False` (B324)
- `api/chat.py` -- All exception handlers chain causes with `raise ... from exc` (B904)
- `api/chat.py` -- Replaced `logger.error` with `logger.exception` in catch blocks (TRY400)
- `api/server.py` -- Replaced f-string logger calls with lazy `%s` formatting (G004)
- `tensor_memory/engine.py` -- Removed unused `Feedback` import (F401), unused `original_query` variable (F841), replaced lambda with named function (E731)
- `tensor_memory/compaction.py` -- Moved import above module-level constant (E402)
- `tensor_memory/embeddings.py` -- Removed stale `noqa: S301` directive (RUF100)
- `tensor_memory/metric.py` -- Removed unused `Path` import (F401)
- `cli/main.py` -- Removed 6 unused imports: `sys`, `Text`, `Progress`, `SpinnerColumn`, `TextColumn`, `Bar` (F401)

### Added
- `.github/workflows/ci.yml` -- CI pipeline: Python 3.12/3.13 matrix, ruff lint, pytest with coverage
- `pyproject.toml` -- Added `[tool.ruff]` configuration (target py312, line-length 100)
- `run-source-linux.sh` / `run-source-mac.sh` -- Added venv fallback and `lint` mode

### Audit
- Bandit security scan: 0 high-severity findings remaining (MD5 marked non-security, pickle usage documented)
- Ruff lint: 0 errors in core code (F, E, W, B, I, UP rules)
- All 106 tests passing

## [0.4.1] - 2026-03-14 17:06 -- Forensic Security & Quality Audit

### Security
- `tensor_memory/embeddings.py` — Hardened `load_cache()`: validate every deserialized pickle entry against expected `(dim,)` float32 shape before accepting it; wrap `pickle.load` in try/except to handle corrupted files gracefully; skip and warn on malformed entries rather than crashing or silently using bad data
- `api/server.py` — Replaced wildcard CORS `allow_origins=["*"]` with localhost-only defaults; configurable via `TENSO_CORS_ORIGINS` env var; restricted allowed methods and headers to only what the API requires

### Fixed
- `tensor_memory/store.py` — `_normalize()` no longer mutates the caller's input array in-place; returns a new array via `vecs / norms` instead of `vecs /= norms`
- `tensor_memory/compaction.py` — Replaced bare `assert` with `raise ValueError` for the messages/scores length check, so it cannot be silently stripped by `-O`
- `tensor_memory/engine.py` — Eliminated O(G×B×N) linear-scan loops in `feedback()` and O(n) per-result scan in `query()` lambda boost; both now use a single O(N) `{id: index}` dict build for O(1) lookups
- `tensor_memory/llm.py` — Wrapped `json.loads()` in streaming generator with `try/except json.JSONDecodeError`; malformed lines are skipped with a warning instead of crashing the stream
- `cli/main.py` — Fixed `status` command showing 0 category biases and inactive projection: wrong keys `category_bias_count`/`projection_active` corrected to `category_count`/`active_projections`
- `api/routes.py` — Added `asyncio.Lock` with double-checked locking around the UMAP cache to prevent concurrent recompute races; added Pydantic `Field` constraints on text (max 32768 chars), `top_k` (1–100), and `hops` (1–10)
- `tensor_memory/compaction.py` — Replaced O(n) char-by-char `_split_sentences` loop with compiled `re.split` pattern
- `benchmarks/run_benchmarks.py` — Fixed import ordering: project imports moved to top of file before class definitions
- `pyproject.toml` — Changed `build-backend` from internal `setuptools.backends._legacy:_Backend` to public `setuptools.build_meta`
- `tests/test_compaction.py` — Updated `test_compact_mismatched_lengths_raises` to expect `ValueError` (was `AssertionError`)

### Audit
- `AUDIT_REPORT.md` — Full forensic audit report with all findings, severities, and fix references
- All 106 tests pass (0 failures)

## [0.4.0] - 2026-03-10 06:30 — Automated Eval Harness & Proof of Concept

### Added
- `benchmarks/eval_harness.py` — 6-phase automated evaluation harness (seed -> rules -> train -> context -> evaluate -> report)
  - 270 real technical memories across 6 domains (programming, devops, security, data_science, architecture, debugging)
  - 15 Lambda rules with concept anchor encoding
  - 50 training queries, 1000 contrastive feedback rounds with hard negative mining
  - 15 context sessions simulating real conversations
  - 80 evaluation queries with domain-based ground truth
  - 6 ablation configs: baseline, +metric, +curvature, +lambda, +importance, full
  - Statistical testing with paired t-tests, NDCG@10, MRR, Recall@5/10
  - Runs in ~12 seconds end-to-end

### Changed
- `tensor_memory/metric.py` — Increased triplet margin 0.2 -> 0.5, aggressive multi-column saddle-point escape (seeds 4 columns of L with 10x scaling)

### Validated — HYPOTHESIS CONFIRMED
- **Full pipeline Recall@10: 0.1400 vs baseline 0.1214 (+15.3%, p=0.0046)**
- Learned metric (g_μν) alone: +14.2% Recall@10 (p=0.0018)
- Training convergence: 34.9% loss reduction over 1000 rounds
- 4862 metric gradient steps with hard negative mining
- Lambda layer improves Recall but degrades MRR (boost calibration needed)
- Results saved to results/eval_harness_results.json

## [0.3.0] - 2026-03-10 05:30 — LLM Chat Integration (Live Memory System)

### Added
- `tensor_memory/llm.py` — Async Ollama LLM chat client with auto-model detection, streaming support, connection pooling
- `tensor_memory/auto_tagger.py` — Auto-tag extraction (keyword + domain term scoring) and lambda intent detection (10 regex patterns with casual-verb filtering)
- `api/chat.py` — 6 new chat API routes: POST /api/chat (full pipeline), POST /api/chat/feedback, GET/DELETE sessions, GET /api/models, GET /api/metrics/history
- `web/chat.js` — Chat panel frontend: message rendering, retrieval drawer with per-layer score breakdowns, inline feedback buttons, lambda toast notifications, canvas sparklines for live metrics
- `web/chat.css` — Chat panel styles: tab navigation, 70/30 grid layout, user/assistant message bubbles, retrieval drawers, sparkline cards, typing indicator, A/B comparison columns
- Tab navigation in dashboard: Dashboard tab (existing) + Chat tab (new)
- Live metrics sidebar with sparkline charts for memories, metric loss, lambda anchors, curvature, feedback count, latency
- A/B comparison mode: side-by-side tensor pipeline vs vanilla cosine retrieval
- Auto-detection of lambda intents: "remember that...", "always...", "never...", "I prefer..." automatically encode as Lambda concept anchors
- `engine.query_with_comparison()` method for atomic baseline + tensor queries
- 19 new tests (test_llm.py, test_auto_tagger.py), total: 106 tests passing

### Validated
- Full chat pipeline: user message -> embed -> store -> lambda detect -> curvature context -> retrieve -> LLM response -> store assistant memory
- Lambda auto-encoding: "Remember that I prefer Python for scripting" correctly detected and encoded as anchor (boost 0.15)
- A/B mode: baseline vs tensor retrieval showing lambda_boost divergence on follow-up queries
- LLM correctly references stored memories in responses: "Based on our previous conversation, I would recommend Python"
- 48 Ollama models detected, llama3:8b used for chat

## [0.1.0] - 2026-03-10

### Added
- Initial project scaffold and directory structure
- Conda environment `tensor-memory` with Python 3.13
- pyproject.toml, requirements.txt, run-source-linux.sh
- All __init__.py module files

## [0.1.1] - 2026-03-10 — API Layer

### Added
- `api/server.py` — FastAPI app with CORS, lifespan engine init, state persistence, static file serving
- `api/routes.py` — Full REST API with 11 endpoints: memories CRUD, query, compare, feedback, rules, metrics, health, compact, UMAP
- Pydantic request/response models for all endpoints
- UMAP projection endpoint with cache invalidation
- Baseline vs Tenso-Metric comparison endpoint for A/B evaluation
- Async error handling with HTTPException throughout
- JSON sanitization for numpy types in metrics output
- Server runs on port 8765

## [0.1.2] - 2026-03-10 03:45 — Web Dashboard

### Added
- `web/index.html` — Single-page dashboard with 7 sections: header, stats, add memory, query pipeline, results comparison, UMAP visualization, lambda rules
- `web/app.js` — Full client application: health polling, query/compare, add memory, feedback (thumbs up/down), UMAP Plotly scatter with topic colors and geodesic paths, lambda rule management, toast notifications, auto-refresh stats every 5s
- `web/style.css` — Neo-noir glass design system: dark #0a0a0f background, glass panels with backdrop-filter blur, teal #00d4aa accent, animated score bars, responsive grid layout, custom scrollbars, toggle switches, badge system, comparison banner, hover glow effects

## [0.2.0] - 2026-03-10 01:40 — Full System Build (Master Control Autonomous)

### Core Layers (tensor_memory/)
- `types.py` — Dataclasses: Memory, RetrievalResult, Feedback, CompactionResult, EngineConfig
- `embeddings.py` — Ollama HTTP client for nomic-embed-text (768d), SHA256 content-hash cache, async batch with connection pooling
- `store.py` — NumPy brute-force vector store, cosine similarity via dot product, custom metric_fn support, save/load persistence
- `metric.py` — Learned Mahalanobis distance (g_μν), contrastive triplet updates with saddle-point escape, SVD compression, low-rank (dim, rank) parameterization
- `curvature.py` — Context covariance warping (G_μν), weighted SVD of conversation embeddings, coherence gating at 0.3
- `lambda_layer.py` — Persistent retrieval biases (Λg_μν), three mechanisms: Gaussian concept anchors, category biases, I+UV^T query projection
- `stress_energy.py` — Multi-signal importance scoring (T_μν): recency decay, role weights, semantic density, explicit markers
- `geodesic.py` — Multi-hop iterative retrieval with momentum, quality gate, early termination, SLERP path tracing
- `compaction.py` — Importance-threshold context partitioning (gravitational collapse)
- `engine.py` — Orchestrator wiring all 8 layers into pipeline: embed → lambda → curvature → search → rank

### API & CLI
- FastAPI server with 15 routes: CRUD, query, compare, feedback, rules, metrics, health, compact, UMAP
- Click CLI: add, query, feedback, bench, demo, serve, status, rule
- Web dashboard: neo-noir glass UI with Plotly UMAP viz, comparison view, live feedback

### Benchmarks & Tests
- 446 synthetic memories across 8 topic clusters with ground truth
- 420 test queries + 20 bridge queries + 200 adversarial triplets
- 6-benchmark harness: metric vs cosine, curvature warping, lambda bias, geodesic chain, ablation, latency
- 87 unit tests passing across 9 test modules, 0 failures

### Validated
- End-to-end pipeline: embed → store → query → retrieve (working with real Ollama embeddings)
- Security query correctly returns SQL injection as #1 result
- Context-aware retrieval: Python context biases results toward Python memories
- API server: all endpoints responding, state persistence working

## [0.2.2] - 2026-03-10 — Benchmark Data Generator Rewrite

### Changed
- `benchmarks/generate_data.py` — Complete rewrite with 5,050 synthetic memories
  - 8 topic clusters (Python, ML, SysAdmin, Physics, Cooking, Music, Finance, Medicine), 625 memories each
  - 64-66 unique hand-crafted multi-sentence snippets per topic, expanded via 12 prefix variations
  - 50 cross-topic bridge memories across 24 domain pairs
  - 400 topic queries + 20 bridge queries with ground truth relevant IDs (3-8 per query)
  - 200 adversarial triplets with lexically similar but semantically wrong-domain negatives
  - Deterministic generation with seed 42
  - Output: `data/memories.json`, `data/queries.json`, `data/triplets.json`, `data/topics.json`

## [0.2.1] - 2026-03-10 04:30 — Benchmark Execution & Dashboard Live

### Fixed
- `benchmarks/run_benchmarks.py` — Added NumpyEncoder for JSON serialization of numpy bool_, integer, floating, and ndarray types

### Benchmark Results (First Run — Cold Start)
- Latency: 12.1ms median (PASS, target < 50ms)
- Learned Metric vs Cosine: +0.0% recall@5 (expected, needs feedback training)
- Curvature Warping: +0.3% precision@5 (expected, needs real context)
- Lambda Bias: neutral (expected, no rules encoded yet)
- Geodesic Chain: -16.6% (expected, metric untrained amplifies noise)
- Full results saved to `results/benchmark_results.json`

### Validated
- Web dashboard live at http://localhost:8765/ with neo-noir glass UI
- All 15 API endpoints responding
- Server running via `conda run -n tensor-memory python -m api.server`
