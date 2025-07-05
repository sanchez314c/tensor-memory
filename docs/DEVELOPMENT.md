# Development

## Environment

```bash
conda activate tensor-memory
pip install -e ".[dev]"
```

The `-e` flag installs in editable mode so changes to Python files are reflected immediately without reinstalling.

## Running the Server

```bash
./run-source-linux.sh serve
```

This activates the conda environment and runs uvicorn with `--reload`. Code changes restart the server automatically.

If you want to run without the script:

```bash
conda activate tensor-memory
uvicorn api.server:app --host 0.0.0.0 --port 8765 --reload
```

The server loads state from `data/state/` on startup if that directory exists.

## Running Tests

```bash
./run-source-linux.sh test
```

Or directly:

```bash
pytest tests/ -v --cov=tensor_memory --cov-report=term-missing
```

The tests use seeded random numpy vectors everywhere, so no Ollama needed. Tests that touch the actual Ollama API don't exist in the unit test suite.

To run a specific test file:

```bash
pytest tests/test_metric.py -v
```

To run a specific test:

```bash
pytest tests/test_metric.py::test_metric_layer_training_improves_recall -v
```

## Benchmark Data and Running Benchmarks

Generate synthetic data first (you only need to do this once):

```bash
./run-source-linux.sh generate
```

This creates `data/memories.json` (5050 memories), `data/queries.json`, `data/triplets.json`, `data/topics.json`.

Run the benchmark suite:

```bash
./run-source-linux.sh bench
```

Or the automated eval harness (produces the published results):

```bash
conda activate tensor-memory
python -m benchmarks.eval_harness
```

Results land in `results/`.

## Interactive Demo

```bash
./run-source-linux.sh demo
```

This opens a terminal REPL where you can type queries and see results. Commands:
- `/add <text>` — store a memory
- `/feedback` — give thumbs up/down on last results
- `/rule <text>` — encode a Lambda rule
- `/stats` — show engine status
- `/quit` — save and exit

## Code Layout

```
tensor_memory/   # Core library — all the math
api/             # FastAPI server and routes
cli/             # Click CLI
benchmarks/      # Eval harness, benchmark suite, data generator
tests/           # Unit tests
web/             # Static frontend (HTML/JS/CSS)
data/            # Benchmark data and state
results/         # Benchmark output JSON
paper/           # Research paper draft
```

## Adding a New Layer

1. Create `tensor_memory/your_layer.py`
2. Add it to `TensoMetricEngine.__init__()` in `engine.py`
3. Wire it into `query()` at the appropriate step
4. Add a flag to `set_ablation()` so benchmarks can isolate it
5. Include a stat in `get_stats()`
6. Add `save` and `load` to `save_state()` / `load_state()`
7. Write tests in `tests/test_your_layer.py`

## Adding a New API Endpoint

Routes are in `api/routes.py` or `api/chat.py`. Pattern:

```python
class MyRequest(BaseModel):
    text: str

class MyResponse(BaseModel):
    result: str

@router.post("/api/my-endpoint", response_model=MyResponse)
async def my_endpoint(body: MyRequest, request: Request):
    engine = _get_engine(request)
    # do work
    return MyResponse(result="done")
```

Add new Pydantic models at the top of the routes file, and use `_get_engine(request)` to access the shared engine.

## State Files

State is persisted to `data/state/` and loaded on server startup. The CLI loads and saves state per-command. If you're debugging and want a clean slate, delete `data/state/` and restart.

## Typical Dev Cycle

1. Make code changes
2. Server auto-reloads (if running with `--reload`)
3. Test via the web UI at http://localhost:8765 or hit endpoints with curl/httpie
4. Run `pytest tests/` to verify nothing broke
5. If touching the eval pipeline, run `python -m benchmarks.eval_harness` to check numbers

## Linting and Formatting

No formatter is configured. The code follows PEP 8 with Google-style docstrings. Type hints are used throughout; the codebase uses `x | y` union syntax requiring Python 3.13+.
