# System Dependencies

External tools required to run Tenso-Metric that are not installed via pip.

## Required

| Dependency | Version | Purpose | Install |
|---|---|---|---|
| Python | >= 3.12 | Runtime | System package manager or pyenv |
| Ollama | Any recent | Embedding model server (nomic-embed-text) + LLM chat | https://ollama.com/download |

## Ollama Models

Pull these before first run:

```bash
ollama pull nomic-embed-text    # Required: 768d embeddings
ollama pull llama3:8b            # Optional: chat functionality
```

## Optional

| Dependency | Purpose | Install |
|---|---|---|
| conda/miniconda | Environment management (alternative to venv) | https://docs.conda.io/en/latest/miniconda.html |

## Notes

- Ollama must be running on `localhost:11434` (default) or set `OLLAMA_URL` env var.
- No GPU required. All math is CPU-only NumPy.
- No database required. State persists as flat files (npy, json, npz, pkl).
