# Installation

## Prerequisites

### Python 3.13

This project requires Python 3.13. It uses `x | y` union type syntax directly (without `from __future__ import annotations`) in several modules. Python 3.12 will break.

Check your version: `python --version`

### Conda

The project uses a Conda environment named `tensor-memory`. If you don't have Conda, install Miniconda:

```bash
# Linux
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh
```

### Ollama

Tenso-Metric needs Ollama running locally for embeddings. The server talks to `http://localhost:11434` by default.

Install Ollama: https://ollama.ai

Then pull the embedding model:

```bash
ollama pull nomic-embed-text
```

This downloads a ~275MB model that produces 768-dimensional embeddings. That dimension is hardcoded throughout the codebase (`EngineConfig.dim = 768`).

For the chat features, you also need a chat model:

```bash
ollama pull llama3
# or any other chat model — the system auto-detects what's available
```

## Setup

### 1. Create the Conda environment

```bash
conda create -n tensor-memory python=3.13 -y
conda activate tensor-memory
```

### 2. Install the package

From the project root:

```bash
pip install -e ".[dev]"
```

This installs:
- The `tensor-memory` CLI entry point
- All runtime dependencies
- Dev dependencies (pytest, pytest-cov, pytest-asyncio)

### 3. Verify Ollama is running

```bash
curl http://localhost:11434/api/tags
```

Should return a JSON list of installed models. If Ollama isn't running, start it:

```bash
ollama serve &
```

### 4. Start the server

```bash
./run-source-linux.sh serve
```

Or directly:

```bash
uvicorn api.server:app --host 0.0.0.0 --port 8765 --reload
```

Open http://localhost:8765 for the web dashboard.

## Dependencies

### Runtime

| Package | Version | Purpose |
|---|---|---|
| numpy | >= 1.26 | All numerical operations, embedding matrix |
| scipy | >= 1.12 | Statistical tests in benchmarks |
| scikit-learn | >= 1.4 | Available but not used in core path |
| fastapi | >= 0.109 | REST API server |
| uvicorn[standard] | >= 0.27 | ASGI server |
| httpx | >= 0.26 | Async HTTP client for Ollama |
| rich | >= 13.7 | CLI output formatting |
| click | >= 8.1 | CLI framework |
| matplotlib | >= 3.8 | Available for plotting |
| plotly | >= 5.18 | UMAP visualization in web UI |
| umap-learn | >= 0.5 | Dimensionality reduction for the /api/umap endpoint |

### Dev Only

| Package | Version | Purpose |
|---|---|---|
| pytest | >= 8.0 | Test runner |
| pytest-cov | >= 4.1 | Coverage reporting |
| pytest-asyncio | >= 0.23 | Async test support |

## Optional: Building from pyproject.toml

```bash
pip install build
python -m build
```

Produces `dist/tenso_metric-0.1.0-py3-none-any.whl` and a source tarball.

## Environment Variables

You can configure the server without editing code:

```bash
export TENSO_MODEL=nomic-embed-text   # Ollama embedding model
export TENSO_CHAT_MODEL=llama3        # Ollama chat model (auto-detects if unset)
export OLLAMA_URL=http://localhost:11434
export TENSO_STATE_DIR=/path/to/state/dir  # Where to persist state
```

## Troubleshooting Setup

**`conda: command not found`**
Conda isn't on your PATH. Run `source ~/miniconda3/etc/profile.d/conda.sh` or add it to your shell init.

**`nomic-embed-text` not found**
Run `ollama pull nomic-embed-text` first.

**`uvicorn: command not found`**
Make sure you activated the conda environment: `conda activate tensor-memory`.

**`umap-learn` install fails on ARM/Mac**
Try `pip install umap-learn --no-binary :all:` or install `llvmlite` first via conda.

See [TROUBLESHOOTING.md](TROUBLESHOOTING.md) for more.
