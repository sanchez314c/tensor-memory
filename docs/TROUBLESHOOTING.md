# Troubleshooting

## Ollama connection refused

Symptom: `ConnectionError: Ollama embedding request failed after 3 retries`

Fix:
```bash
ollama serve    # start Ollama in background
curl http://localhost:11434/api/tags    # verify it's up
```

If you're running Ollama on a different machine, set `OLLAMA_URL=http://192.168.x.x:11434` before starting the server.

## "nomic-embed-text" model not found

```bash
ollama pull nomic-embed-text
```

The model is ~275MB. Check it's available: `ollama list`

## Python version error at import time

Symptom: `SyntaxError: unsupported operand type(s)` or `TypeError` on `x | y` syntax.

This project uses `x | y` union type syntax without `from __future__ import annotations`. It requires Python 3.13.

```bash
python --version    # should show 3.13.x
conda activate tensor-memory
which python        # should point into the conda env
```

## Tests failing with import errors

Make sure you're in the right environment and installed editable:

```bash
conda activate tensor-memory
pip install -e ".[dev]"
pytest tests/ -v
```

If you see `ModuleNotFoundError: No module named 'tensor_memory'`, the editable install failed. Check that you ran pip from the project root (where `pyproject.toml` is).

## UMAP endpoint slow or timing out

The `/api/umap` endpoint runs UMAP dimensionality reduction on the full embedding matrix. With thousands of memories, this takes seconds. The result is cached by store hash, so it only recomputes when new memories are added.

If it's too slow for your use case, either:
1. Accept the first-call latency (subsequent calls hit cache)
2. Disable the endpoint by removing the `@router.get("/api/umap")` route in `api/routes.py`

## Metric not learning

The MetricLayer needs real contrastive signal. Things that don't work:
- Providing the same IDs as both good and bad
- Only providing one feedback round
- Providing IDs that don't exist in the store

Check that feedback is reaching the metric:
```bash
curl http://localhost:8765/api/metrics | python -m json.tool | grep metric_training
```

If `metric_training_steps` stays at 0, your feedback calls aren't hitting valid memory IDs.

For meaningful improvement you need ~50+ feedback rounds. The eval harness uses 1000.

## State not persisting after server restart

The server saves state on clean shutdown. If killed with SIGKILL or a hard crash, the last save is what you get.

Check the state directory:
```bash
ls -la data/state/
# Should have: store.json, store_embeddings.npy, metric.npz, embed_cache.pkl, etc.
```

If the directory doesn't exist, the server will create it. If it's not writable, the save fails silently. Check logs for `Failed to save state on shutdown: ...`.

To change where state is saved: `export TENSO_STATE_DIR=/path/to/your/state`

## Server startup fails: "State loaded" but 0 memories

The store metadata (`store.json`) loaded fine but the embeddings matrix (`store_embeddings.npy`) was missing or corrupt. This can happen if a previous run crashed mid-save.

Fix: Delete `data/state/` and start fresh, or restore from backup.

## Curvature not activating

Symptom: `curvature_active: false` in `/api/metrics`, queries aren't warped.

The curvature layer only activates when context embeddings have coherence > 0.3 (average pairwise cosine similarity). If your context messages are on very different topics, coherence is too low to warp.

Check: `curl http://localhost:8765/api/metrics | python -m json.tool | grep curvature_coherence`

Values below 0.3 mean warping is gated off. This is intentional — incoherent context shouldn't bias retrieval.

## Lambda intent not being detected

The auto-detection in chat only fires on specific patterns at the START of a sentence:
- "Remember that ..."
- "Always ..."
- "Never ..."
- "I prefer ..."
- "My name is ..."
- "Important: ..."

It also filters casual usage. "I always eat pizza on Fridays" won't encode because "eat" is in the casual verbs list.

Use `POST /api/rules` directly if you want to force-encode a rule without pattern matching.

## umap-learn install failure

On some systems, `umap-learn` fails to install due to `llvmlite` / `numba` issues.

Try:
```bash
conda install -c conda-forge umap-learn
```

Or build from source:
```bash
pip install umap-learn --no-binary :all:
```

If all else fails, the server runs fine without it — the `/api/umap` endpoint just returns a 500.

## benchmark_results.json has all 0.0% improvements

This is expected on a cold start with no training. The benchmarks need:
1. Feedback training (benchmark 1 trains internally with 50 rounds by default)
2. Real conversation context (curvature benchmark needs topic-coherent messages)
3. Lambda rules encoded (lambda bias benchmark encodes 3 Python rules internally)

The published numbers came from `benchmarks/eval_harness.py` which runs a proper 1000-round training protocol.

## Conda not found

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate tensor-memory
```

Add that source line to your `~/.bashrc` to make it permanent.
