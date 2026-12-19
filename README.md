> **IN PROGRESS. USE AT YOUR OWN RISK.**
> This project is unfinished and changes without notice.

# Tenso-Metric

**Einstein Field Equation-inspired memory retrieval for AI agents.**

Standard RAG does flat cosine similarity. Tenso-Metric makes retrieval adaptive, context-sensitive, and self-improving by mapping the structure of Einstein's Field Equations onto the retrieval geometry:

```
G_μν + Λg_μν = (8πG/c⁴) T_μν

G_μν  →  CurvatureLayer     (conversation context warps retrieval)
g_μν  →  MetricLayer        (similarity evolves from user feedback)
Λg_μν →  LambdaLayer        (persistent knowledge encoded as geometry, not tokens)
T_μν  →  StressEnergyLayer  (multi-signal importance scoring)
```

The Lambda pattern, persistent knowledge encoded directly into the retrieval function rather than prepended as context tokens, has no published precedent.

## Validated Results

From the automated eval harness (`benchmarks/eval_harness.py`):

- Full pipeline Recall@10: **0.1400 vs baseline 0.1214 (+15.3%, p=0.0046)**
- Learned metric (g_μν) alone: +14.2% Recall@10 (p=0.0018)
- Training convergence: 34.9% loss reduction over 1000 feedback rounds
- Latency: 12.1ms median query time (target < 50ms)

## Quick Start

```bash
# Create environment
conda create -n tensor-memory python=3.13 -y
conda activate tensor-memory
pip install -e ".[dev]"

# Start Ollama with the embedding model
ollama pull nomic-embed-text

# Launch the API server + web dashboard
./run-source-linux.sh serve
# Open http://localhost:8765
```

See [docs/QUICK_START.md](docs/QUICK_START.md) for the full setup walkthrough.

## Installation

Requires Python 3.13, Ollama running locally with `nomic-embed-text`. Full prerequisites in [docs/INSTALLATION.md](docs/INSTALLATION.md).

```bash
pip install -e .
```

## CLI Usage

```bash
tensor-memory add "Python decorators are syntactic sugar for higher-order functions"
tensor-memory query "how do decorators work" --hops 3
tensor-memory feedback --query "decorators" --good <id> --bad <id>
tensor-memory serve --port 8765
tensor-memory demo
tensor-memory status
```

## API

The FastAPI server runs on port 8765. Full reference in [docs/API.md](docs/API.md).

Key endpoints:

| Method | Path | Purpose |
|--------|------|---------|
| POST | /api/memories | Add a memory |
| POST | /api/query | Retrieve with full pipeline |
| POST | /api/query/compare | A/B: tensor vs baseline cosine |
| POST | /api/feedback | Train the metric layer |
| POST | /api/rules | Encode a Lambda concept anchor |
| GET | /api/umap | 2D projection of memory space |
| GET | /api/metrics | Engine statistics |
| POST | /api/chat | Memory-augmented LLM chat |

## Architecture

```
tensor_memory/
  engine.py          # Orchestrator: wires all layers into the pipeline
  types.py           # Memory, RetrievalResult, Feedback, EngineConfig
  embeddings.py      # OllamaEmbedder (nomic-embed-text, 768d, cached)
  store.py           # VectorStore (NumPy brute-force, <50K vectors)
  metric.py          # MetricLayer: learned Mahalanobis distance (g_μν)
  curvature.py       # CurvatureLayer: context covariance warping (G_μν)
  lambda_layer.py    # LambdaLayer: persistent retrieval biases (Λg_μν)
  stress_energy.py   # StressEnergyLayer: importance scoring (T_μν)
  geodesic.py        # GeodesicRetriever: multi-hop iterative retrieval
  compaction.py      # ContextCompactor: importance-threshold partitioning
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full system design.

## Running Tests

```bash
./run-source-linux.sh test
# or directly:
pytest tests/ -v --cov=tensor_memory --cov-report=term-missing
```

## Benchmarks

```bash
# Generate synthetic data first
./run-source-linux.sh generate

# Run the full benchmark suite
./run-source-linux.sh bench

# Or run the automated eval harness
python -m benchmarks.eval_harness
```

Results are saved to `results/`.

## Project Name

The package is named `tenso-metric` in `pyproject.toml`. The Python module is `tensor_memory`. Both refer to the same system.

## License

MIT License. Copyright (c) 2026 Jason Paul Michaels.

## Author

J. Michaels — [github.com/sanchez314c](https://github.com/sanchez314c)
