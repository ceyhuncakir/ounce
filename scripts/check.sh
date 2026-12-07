#!/usr/bin/env bash
# Everything that must pass before a change is done: formatting, lints and
# type checks for both languages, the documentation build, the Rust tests, a
# fresh build of the Python extension, and the Python tests.
#
#   scripts/check.sh            run it all
#   JOBS=4 scripts/check.sh     limit parallel compiler jobs
#
# Uses the virtualenv in .venv, creating it on first use.
set -euo pipefail
cd "$(dirname "$0")/.."

jobs="${JOBS:-$(( $(nproc 2>/dev/null || echo 4) / 2 ))}"
step() { printf '\n\033[1m== %s\033[0m\n' "$1"; }

step "tools"
if [ ! -x .venv/bin/python ]; then
    uv venv .venv
fi
# Quick when they are already there.
uv pip install --quiet --python .venv/bin/python "maturin>=1.9.4,<2" "pytest>=8" "numpy>=1.24" "ruff>=0.17" "mypy>=2"

step "format"
cargo fmt --all -- --check
.venv/bin/ruff format --check python tests scripts examples

step "lint"
# The lint policy is in Cargo.toml ([workspace.lints]) and pyproject.toml.
cargo clippy --workspace --all-targets -j "$jobs" -- -D warnings
.venv/bin/ruff check python tests scripts examples
.venv/bin/mypy

step "documentation"
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps -p ounce -p ounce-cli -j "$jobs"

step "Rust tests"
# All of them, even after one fails: a second failure is worth knowing about.
cargo test -p ounce -p ounce-cli -j "$jobs" --no-fail-fast

step "Python extension"
VIRTUAL_ENV="$PWD/.venv" PATH="$PWD/.venv/bin:$PATH" maturin develop --release --uv -j "$jobs"

step "Python tests"
.venv/bin/python -m pytest tests

printf '\n\033[1mall checks passed\033[0m\n'
