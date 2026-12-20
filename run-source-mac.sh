#!/bin/bash
# Tenso-Metric Dev Launcher (macOS)
# Usage: ./run-source-mac.sh [serve|bench|demo|test|generate|lint]

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Try conda first, then venv (create if missing), then system Python
if command -v conda &>/dev/null && conda env list 2>/dev/null | grep -q "tensor-memory"; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate tensor-memory
elif [ -f "$SCRIPT_DIR/.venv/bin/activate" ]; then
    source "$SCRIPT_DIR/.venv/bin/activate"
else
    echo "[TENSO-METRIC] Creating virtual environment..."
    python3 -m venv "$SCRIPT_DIR/.venv"
    source "$SCRIPT_DIR/.venv/bin/activate"
    echo "[TENSO-METRIC] Installing dependencies..."
    pip install -e ".[dev]"
fi

MODE="${1:-serve}"

case "$MODE" in
    serve)
        echo "[TENSO-METRIC] Starting API server on port 8765..."
        python -m uvicorn api.server:app --host 0.0.0.0 --port 8765 --reload
        ;;
    bench)
        echo "[TENSO-METRIC] Running benchmark suite..."
        python -m benchmarks.run_benchmarks "${@:2}"
        ;;
    demo)
        echo "[TENSO-METRIC] Starting interactive demo..."
        python -m cli.main demo
        ;;
    test)
        echo "[TENSO-METRIC] Running tests..."
        python -m pytest tests/ -v --cov=tensor_memory --cov-report=term-missing "${@:2}"
        ;;
    generate)
        echo "[TENSO-METRIC] Generating benchmark data..."
        python -m benchmarks.generate_data "${@:2}"
        ;;
    lint)
        echo "[TENSO-METRIC] Running linter..."
        python -m ruff check tensor_memory/ api/ cli/
        ;;
    *)
        echo "Usage: $0 {serve|bench|demo|test|generate|lint}"
        exit 1
        ;;
esac
