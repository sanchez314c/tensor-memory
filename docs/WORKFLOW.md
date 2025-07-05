# Workflow

## Day-to-Day Development

```bash
conda activate tensor-memory
./run-source-linux.sh serve    # starts server on :8765 with --reload
```

Make changes. Server auto-reloads. Test in browser or with curl. Run tests when you're done:

```bash
pytest tests/ -v
```

If you touched the retrieval pipeline (any file in `tensor_memory/`), also run the eval harness to check recall didn't regress:

```bash
python -m benchmarks.eval_harness
```

## Research Workflow

The research loop:
1. Idea in `paper/sections/` or `IMPLEMENT.md`
2. Implement in `tensor_memory/`
3. Write unit tests
4. Run `benchmarks/eval_harness.py` for numbers
5. Update results in `paper/sections/05-results.md`
6. Update `CHANGELOG.md`

## Benchmark Cycle

Generate synthetic data once, reuse it:

```bash
./run-source-linux.sh generate
# Creates: data/memories.json (5050 entries), data/queries.json, data/triplets.json
```

Run the full benchmark suite (6 hypotheses, t-tests, results to `results/`):

```bash
./run-source-linux.sh bench
```

Run the authoritative eval harness (the one that produced published results):

```bash
python -m benchmarks.eval_harness
# Takes ~12 seconds, saves to results/eval_harness_results.json
```

## Adding a New Layer

1. `tensor_memory/your_layer.py` — implement the class
2. `engine.py` — instantiate in `__init__`, wire into `query()`, add to `set_ablation()`, `get_stats()`, `save_state()`, `load_state()`
3. `tests/test_your_layer.py` — unit tests
4. `benchmarks/eval_harness.py` or `run_benchmarks.py` — add ablation config
5. `CHANGELOG.md` — document what changed
6. `docs/ARCHITECTURE.md` — update the layer table and pipeline description

## Git Conventions

Commit format: `type: short description`

Types:
- `feat:` — new layer, new endpoint, new CLI command
- `fix:` — bug fix
- `bench:` — benchmark changes, eval harness updates
- `test:` — test-only changes
- `docs:` — documentation only
- `refactor:` — internal restructuring, no behavior change
- `paper:` — paper sections, math formalization

No PR process for this research project. Direct commits to main are fine.

## State Management

State saves on clean server shutdown. If you need a fresh start:

```bash
rm -rf data/state/
./run-source-linux.sh serve
```

If you want to preserve state between sessions, always stop the server cleanly (Ctrl+C, wait for "State saved" in the logs).

## What The `run-source-linux.sh` Script Does

```bash
./run-source-linux.sh serve      # uvicorn api.server:app --reload on :8765
./run-source-linux.sh bench      # python -m benchmarks.run_benchmarks
./run-source-linux.sh demo       # python -m cli.main demo (terminal REPL)
./run-source-linux.sh test       # pytest tests/ -v --cov=tensor_memory
./run-source-linux.sh generate   # python -m benchmarks.generate_data
```

It activates the `tensor-memory` conda environment before each command.
