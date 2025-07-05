# Build and Compile

Tenso-Metric is a pure Python project. There's nothing to compile in the traditional sense — no C extensions, no native dependencies to build.

## Build System

`pyproject.toml` uses setuptools:

```toml
[build-system]
requires = ["setuptools>=68.0", "wheel"]
build-backend = "setuptools.backends._legacy:_Backend"
```

Packages discovered automatically via `setuptools.packages.find` including `tensor_memory*`, `api*`, `cli*`, `benchmarks*`.

## Development Install

For working on the code:

```bash
conda activate tensor-memory
pip install -e ".[dev]"
```

Editable mode (`-e`) means Python imports directly from the source tree. No reinstall needed when you edit `.py` files.

## Building a Distribution

```bash
conda activate tensor-memory
pip install build
python -m build
```

Output in `dist/`:
- `dist/tenso_metric-0.1.0-py3-none-any.whl`
- `dist/tenso_metric-0.1.0.tar.gz`

## Installing from Distribution

```bash
pip install dist/tenso_metric-0.1.0-py3-none-any.whl
```

## CLI Entry Point

Defined in `pyproject.toml`:

```toml
[project.scripts]
tensor-memory = "cli.main:cli"
```

After install, `tensor-memory` is available on PATH. It calls the `cli` Click group in `cli/main.py`.

## The Run Script

`run-source-linux.sh` is the recommended way to run things in development:

```bash
./run-source-linux.sh serve      # Start API server on port 8765 with --reload
./run-source-linux.sh bench      # Run benchmark suite
./run-source-linux.sh demo       # Interactive terminal demo
./run-source-linux.sh test       # Run pytest
./run-source-linux.sh generate   # Generate synthetic benchmark data
```

The script activates the conda environment before running. Edit it if you need to change the port or add flags.

## umap-learn

`umap-learn` is the only dependency that sometimes needs special handling. It depends on `numba` and `llvmlite`, which can be problematic on some systems.

If `pip install umap-learn` fails:

```bash
conda install -c conda-forge umap-learn
```

Or skip umap-learn if you don't need the UMAP visualization endpoint (it fails gracefully with a 500 error if umap isn't importable).

## No Lock File

There's no `requirements.lock` or `conda-lock.yml`. The `requirements.txt` has flexible version bounds. Tested on Python 3.13 with the versions listed in `requirements.txt`. If you hit a compatibility issue, pin problematic packages in your environment.
