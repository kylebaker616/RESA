#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
uv sync --frozen
uv run python -c "import pom_resa_full, torch, transformers; print('recreate_ok', pom_resa_full.__version__, torch.__version__, transformers.__version__)"
uv run resa-full doctor
