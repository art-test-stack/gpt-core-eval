#!/usr/bin/env bash
# Build the Rust data-loading path (optional accelerator for prepared-cache
# hits). The Python baseline in core_eval.data needs no build.
# Usage: bash benchmarks/build_dataloader.sh [path-to-venv-python]
set -euo pipefail
cd "$(dirname "$0")/../rust/core_eval_dataloader"
PY="${1:-python3}"
VENV_DIR="$(dirname "$(dirname "$PY")")"
VIRTUAL_ENV="$VENV_DIR" PATH="$VENV_DIR/bin:$PATH" maturin develop --release
"$PY" -c "import _core_eval_dataloader as m; print(m.ping())"
