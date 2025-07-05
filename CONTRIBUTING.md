# Contributing to Tenso-Metric

Thanks for your interest. Here's how to contribute.

## Getting Started

```bash
git clone https://github.com/sanchez314c/tensor-memory
cd tensor-memory
conda create -n tensor-memory python=3.13 -y
conda activate tensor-memory
pip install -e ".[dev]"
```

You'll need Ollama running locally with `nomic-embed-text` pulled for any tests that touch the embedding layer. Tests that don't need the network use random unit vectors and run without Ollama.

## Running Tests

```bash
./run-source-linux.sh test
# runs: pytest tests/ -v --cov=tensor_memory --cov-report=term-missing
```

All 106+ tests must pass before submitting a PR.

## Code Standards

- Python 3.13. Type hints on all public functions.
- Follow the existing docstring style (brief summary, then Parameters/Returns blocks for non-trivial functions).
- Files stay under 800 lines. One class per file for the core `tensor_memory/` modules.
- No external dependencies added without discussion. The current stack (numpy, scipy, scikit-learn, fastapi, httpx, rich, click, plotly, umap-learn) was chosen deliberately.
- Never mutate objects in place when the function signature implies it returns a value.
- Error messages must be actionable. "Failed to embed" is not useful. "Ollama embedding request failed after 3 retries: Connection refused at http://localhost:11434" is.

## Structure

```
tensor_memory/   core layer implementations
api/             FastAPI server and routes
cli/             Click CLI
benchmarks/      evaluation harness and data generators
tests/           pytest tests, one file per module
web/             static dashboard (HTML/JS/CSS, no build system)
```

## Adding a Feature

1. Write the test first in `tests/test_<module>.py`. It must fail.
2. Implement the feature until the test passes.
3. Run the full suite. No regressions.
4. Update `docs/` if the public API or architecture changed.
5. Add a `CHANGELOG.md` entry under a new version heading.

## PR Process

- One PR per feature or fix.
- Title: `<type>: <description>` using types: feat, fix, refactor, test, docs, perf.
- Description should explain the *why*, not just list the files changed.
- Link to any relevant issue.
- Keep diffs focused. Don't refactor unrelated code in the same PR.

## Reporting Bugs

Use the GitHub issue template. Include:
- Python version, OS
- Exact error message and traceback
- Minimal reproduction steps
- What you expected vs what happened

## Security Issues

Do not file public issues for security vulnerabilities. See [SECURITY.md](SECURITY.md).
