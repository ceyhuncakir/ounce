#!/usr/bin/env bash
# Everything that must pass before a change is done: formatting, lints, the
# Rust tests, a fresh build of the Python extension, and the Python tests.
#
#   scripts/check.sh            run it all
#   JOBS=4 scripts/check.sh     limit parallel compiler jobs
#
# Uses the virtualenv in .venv, creating it on first use.
set -euo pipefail
cd "$(dirname "$0")/.."

jobs="${JOBS:-$(( $(nproc 2>/dev/null || echo 4) / 2 ))}"
step() { printf '\n\033[1m== %s\033[0m\n' "$1"; }

step "format"
cargo fmt --all -- --check

step "lint"
cargo clippy --workspace --all-targets -j "$jobs" -- -D warnings

step "Rust tests"
cargo test -p ounce -p ounce-cli -j "$jobs"

step "Python extension"
if [ ! -x .venv/bin/python ]; then
    uv venv .venv
    uv pip install --python .venv/bin/python "maturin>=1.9.4,<2" pytest numpy
fi
VIRTUAL_ENV="$PWD/.venv" PATH="$PWD/.venv/bin:$PATH" maturin develop --release --uv -j "$jobs"

step "Python tests"
.venv/bin/python -m pytest tests

printf '\n\033[1mall checks passed\033[0m\n'
