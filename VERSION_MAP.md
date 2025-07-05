# Version Map

Tracks what changed when and what state the system was in at each release.

## Current: v0.4.2

**Date:** 2026-03-10
**Branch:** main
**Python:** 3.13
**Key results:** Full pipeline Recall@10 +15.3% vs baseline (p=0.0046)

---

## v0.4.2 -- 2026-04-05

Pipeline audit and code quality pass.

**Fixed:**
- `pyproject.toml` -- `dependencies` was nested under `[project.urls]` instead of `[project]`, breaking `pip install -e .`
- `pyproject.toml` -- `requires-python` loosened from `>=3.13` to `>=3.12` for broader compatibility
- `api/routes.py` -- All exception handlers now chain with `raise ... from e`
- `api/routes.py` -- MD5 hash marked `usedforsecurity=False` to silence Bandit B324
- `api/chat.py` -- All exception handlers now chain with `raise ... from exc`
- `api/chat.py` -- `logger.error` replaced with `logger.exception` in catch blocks
- `api/server.py` -- All f-string logger calls replaced with `%s` format for lazy evaluation
- `tensor_memory/engine.py` -- Removed unused `Feedback` import, unused `original_query` variable, replaced lambda expression with named function
- `tensor_memory/compaction.py` -- Fixed E402: import moved above module-level constant
- `tensor_memory/embeddings.py` -- Removed stale `noqa: S301` directive
- `tensor_memory/metric.py` -- Removed unused `Path` import
- `cli/main.py` -- Removed 6 unused imports (`sys`, `Text`, `Progress`, `SpinnerColumn`, `TextColumn`, `Bar`)

**Added:**
- `.github/workflows/ci.yml` -- GitHub Actions CI with Python 3.12/3.13 matrix, ruff lint, pytest
- `pyproject.toml` -- ruff configuration section
- Run scripts updated with venv fallback and `lint` mode

**Test count:** 106 (all passing)

---

## v0.4.0 -- 2026-03-10 06:30

Automated eval harness and hypothesis validation.

**New files:**
- `benchmarks/eval_harness.py` — 6-phase automated evaluation (seed, rules, train, context, evaluate, report)

**Changed:**
- `tensor_memory/metric.py` — Triplet margin raised from 0.2 to 0.5. Saddle-point escape seeds 4 columns of L at 10x scaling instead of 1.

**Results validated:**
- Full pipeline Recall@10: 0.1400 vs baseline 0.1214 (+15.3%, p=0.0046)
- Learned metric alone: +14.2% Recall@10 (p=0.0018)
- 34.9% training loss reduction over 1000 rounds
- 4862 metric gradient steps

**Known issues at this version:**
- Lambda layer improves Recall but slightly degrades MRR — boost calibration unresolved
- Context sessions show minimal delta (curvature coherence gating may be too strict at 0.3)

---

## v0.3.0 — 2026-03-10 05:30

LLM chat integration.

**New files:**
- `tensor_memory/llm.py` — OllamaLLM with streaming and auto-detection
- `tensor_memory/auto_tagger.py` — extract_tags() and detect_lambda_intent()
- `api/chat.py` — 6 chat endpoints
- `web/chat.js`, `web/chat.css` — Chat panel frontend

**API changes:**
- Added: `POST /api/chat`, `POST /api/chat/feedback`, `GET/DELETE /api/chat/sessions/{id}`, `GET /api/models`, `GET /api/metrics/history`

**Test count:** 106 (added test_llm.py, test_auto_tagger.py)

---

## v0.2.2 — 2026-03-10

Benchmark data generator rewrite.

**Changed:**
- `benchmarks/generate_data.py` — 5050 synthetic memories, 8 topic clusters, 64-66 snippets per topic with 12 prefix variations, 50 cross-topic bridge memories, 400 topic queries + 20 bridge queries

---

## v0.2.1 — 2026-03-10 04:30

Benchmark execution fixes and web dashboard live.

**Fixed:**
- `benchmarks/run_benchmarks.py` — Added NumpyEncoder for numpy bool_/integer/floating/ndarray serialization

**First benchmark run results:**
- Latency: 12.1ms median (pass)
- Metric vs cosine: +0.0% (expected, no training yet)
- Curvature: +0.3% (expected, needs real context)

---

## v0.2.0 — 2026-03-10 01:40

Full system build.

**New files:** All `tensor_memory/*.py` modules, `api/server.py`, `api/routes.py`, `cli/main.py`, `benchmarks/run_benchmarks.py`, web UI, all tests.

**Test count:** 87 across 9 test modules

**Architecture finalized:**
- VectorStore: NumPy brute-force (no FAISS)
- MetricLayer: M = I + L @ L^T, low-rank
- State persistence: .npy + .json + .npz

---

## v0.1.2 — 2026-03-10 03:45

Web dashboard.

**New files:** `web/index.html`, `web/app.js`, `web/style.css`
Neo-noir glass design system. UMAP Plotly scatter. Live comparison view.

---

## v0.1.1 — 2026-03-10

API layer.

**New files:** `api/server.py`, `api/routes.py`
11 endpoints. Pydantic models throughout. Port 8765.

---

## v0.1.0 — 2026-03-10

Initial scaffold.

- Conda environment `tensor-memory`, Python 3.13
- `pyproject.toml`, `requirements.txt`, `run-source-linux.sh`
- All `__init__.py` files

---

## Planned: v0.5.0

- Lambda boost calibration (resolve MRR regression)
- Curvature coherence threshold tuning
- FAISS integration option for large-scale (>50K vectors)
- Paper draft completion
