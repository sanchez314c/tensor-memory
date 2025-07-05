# Tech Stack

## Runtime Dependencies

| Package | Version | Why |
|---|---|---|
| Python | 3.13 | Required for `x \| y` union syntax without future imports |
| numpy | >= 1.26 | Everything: embedding matrix, all layer math, brute-force dot product search |
| scipy | >= 1.12 | Paired t-tests in benchmark harness (`scipy.stats.ttest_rel`). Not in the hot path. |
| scikit-learn | >= 1.4 | Available but not currently used in core pipeline |
| fastapi | >= 0.109 | REST API framework. Pydantic model validation, async routing, lifespan context. |
| uvicorn[standard] | >= 0.27 | ASGI server. The `[standard]` extra adds websocket support and uvloop. |
| httpx | >= 0.26 | Async HTTP client for Ollama. Connection pooling, retry logic, timeout handling. |
| rich | >= 13.7 | CLI output: tables, panels, progress spinners, color formatting |
| click | >= 8.1 | CLI framework. The `cli` Click group and all subcommands. |
| matplotlib | >= 3.8 | Available but not in the hot path |
| plotly | >= 5.18 | UMAP scatter plot in the web dashboard (via CDN in index.html) |
| umap-learn | >= 0.5 | Dimensionality reduction for `/api/umap`. Reduces `(N, 768)` to `(N, 2)`. |

## Dev Dependencies

| Package | Version | Why |
|---|---|---|
| pytest | >= 8.0 | Test runner |
| pytest-cov | >= 4.1 | Coverage reporting |
| pytest-asyncio | >= 0.23 | `asyncio_mode = "auto"` runs async tests without explicit mark |

## External Services

| Service | Version | Why |
|---|---|---|
| Ollama | any recent | Embedding and LLM inference via HTTP at localhost:11434 |
| nomic-embed-text | any | The embedding model. 768-dimensional output, SHA256-cached. |
| llama3 (or any chat model) | any | For the chat endpoints. Auto-detected from available models. |

## What's Deliberately NOT Used

**FAISS** — Not needed at < 50K vectors. Brute-force NumPy dot product is fast enough (12ms median) and avoids a C dependency.

**SQLite / any database** — State is persisted as plain files (`.npy`, `.json`, `.pkl`, `.npz`). No database overhead, no schema migrations.

**Sentence-transformers** — Embedding goes through Ollama directly for consistency and to avoid running two model serving stacks.

**LangChain / LlamaIndex** — No framework. All retrieval logic written from scratch to maintain control over the geometry.

**PyTorch / TensorFlow** — No deep learning framework needed. The metric learning uses manual gradient computation with NumPy. Every gradient step is readable math.

**Redis / any cache service** — The embedding cache is an in-memory dict backed by pickle. Fast enough.

## Frontend Stack

The web dashboard is plain JavaScript with no build step.

| Technology | Purpose |
|---|---|
| HTML5 | `web/index.html` — single-page dashboard |
| Vanilla JS | `web/app.js` — API calls, DOM updates, UMAP rendering |
| CSS | `web/style.css`, `web/chat.css` — Neo-noir glass design system |
| Plotly.js | Loaded via CDN. Used for UMAP scatter plot. |
| Canvas API | Sparkline charts in the chat metrics sidebar |

No React, no npm, no bundler. Files are served as static assets by FastAPI's `StaticFiles`.

## Design Choices

**NumPy-only math:** All layer computation (metric distance, curvature SVD, lambda Gaussian kernels, importance scoring) is pure NumPy. Readable, testable without ML infrastructure, fast enough.

**Async throughout:** All I/O is async (httpx for Ollama, FastAPI endpoints). Batch embedding uses `asyncio.gather` with a semaphore cap of 10 concurrent requests.

**No ORM:** State is serialized directly to files. Schema documented in `AGENTS.md` and `ARCHITECTURE.md`.

**Conda, not pip-only:** Python 3.13 pinning is more reliable in Conda environments, especially on Linux with system Python conflicts.
