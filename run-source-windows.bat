@echo off
REM Tenso-Metric Dev Launcher (Windows)
REM Usage: run-source-windows.bat [serve|bench|demo|test]

SET SCRIPT_DIR=%~dp0
cd /d "%SCRIPT_DIR%"

REM Activate conda env
call conda activate tensor-memory

SET MODE=%1
IF "%MODE%"=="" SET MODE=serve

IF "%MODE%"=="serve" (
    echo [TENSO-METRIC] Starting API server on port 8765...
    python -m uvicorn api.server:app --host 0.0.0.0 --port 8765 --reload
) ELSE IF "%MODE%"=="bench" (
    echo [TENSO-METRIC] Running benchmark suite...
    python -m benchmarks.run_benchmarks
) ELSE IF "%MODE%"=="demo" (
    echo [TENSO-METRIC] Starting interactive demo...
    python -m cli.main demo
) ELSE IF "%MODE%"=="test" (
    echo [TENSO-METRIC] Running tests...
    python -m pytest tests/ -v --cov=tensor_memory --cov-report=term-missing
) ELSE IF "%MODE%"=="generate" (
    echo [TENSO-METRIC] Generating benchmark data...
    python -m benchmarks.generate_data
) ELSE (
    echo Usage: %0 {serve^|bench^|demo^|test^|generate}
    exit /b 1
)
