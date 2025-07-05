# Deployment

## Local Development

The standard way:

```bash
./run-source-linux.sh serve
```

Runs on `0.0.0.0:8765` with `--reload`. State persisted to `data/state/`.

## Running as a Background Service

```bash
conda activate tensor-memory
nohup uvicorn api.server:app --host 0.0.0.0 --port 8765 > server.log 2>&1 &
echo $! > server.pid
```

Stop it:
```bash
kill $(cat server.pid)
```

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `TENSO_MODEL` | `nomic-embed-text` | Ollama embedding model |
| `TENSO_CHAT_MODEL` | auto-detect | Ollama LLM. Auto-picks from: llama3, llama3.1, llama3.2, qwen3, gemma3, mistral |
| `OLLAMA_URL` | `http://localhost:11434` | Ollama server URL |
| `TENSO_STATE_DIR` | `<project_root>/data/state` | Where state files are persisted |

## State Management

State is saved on clean shutdown via the FastAPI lifespan context. Hard kills (SIGKILL, power loss) leave the last clean save. Files are saved one-by-one — backup before major changes.

**Backup state:**
```bash
cp -r data/state data/state.backup.$(date +%Y%m%d_%H%M%S)
```

**Clear state (start fresh):**
```bash
rm -rf data/state/
```

**State files:**

| File | Purpose | Safe to delete? |
|---|---|---|
| `store.json` | Memory metadata | Only paired with .npy |
| `store_embeddings.npy` | Embedding matrix | Only paired with .json |
| `metric.npz` | Learned metric | Yes — resets to cosine |
| `lambda.json` | Lambda metadata | Yes — loses rules |
| `lambda.npz` | Lambda projections | Yes — loses skills |
| `embed_cache.pkl` | SHA256 -> embedding dict | Yes — rebuilds on use |
| `engine_config.json` | Config + stats snapshot | Yes — not loaded on startup |

## Restricting Access

The server has no auth. By default it binds to `0.0.0.0`.

**localhost only:**
```bash
uvicorn api.server:app --host 127.0.0.1 --port 8765
```

**nginx reverse proxy with basic auth:**
```nginx
location /tenso/ {
    auth_basic "Tenso-Metric";
    auth_basic_user_file /etc/nginx/.htpasswd;
    proxy_pass http://127.0.0.1:8765/;
}
```

## Distribution

Not published to PyPI. Install from source:

```bash
git clone https://github.com/sanchez314c/tensor-memory.git
cd tensor-memory
conda create -n tensor-memory python=3.13 -y
conda activate tensor-memory
pip install -e .
```

Or build a wheel:
```bash
pip install build
python -m build
pip install dist/tenso_metric-0.1.0-py3-none-any.whl
```

## Scaling Notes

The server is single-process asyncio. Multiple uvicorn workers (`--workers N`) give N independent engine instances that don't share state. Not recommended.

The real bottleneck at scale is the embedding call to Ollama — not retrieval. The embedding cache eliminates repeat embeds. For bulk ingestion, pre-warm the cache by embedding your corpus before the server goes live.

The UMAP endpoint (`GET /api/umap`) is the CPU-intensive path. It runs UMAP reduction on the full matrix, cached by store hash. With 50K+ memories, consider disabling this endpoint.
