"""Shared helpers for the Python tests.

The store is plain files, so the tests read results straight from disk
instead of going through any reading API.
"""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path

import ounce
import pytest


@pytest.fixture(autouse=True)
def _no_leftover_run(monkeypatch):
    """Every test starts and ends without a current run or stray settings."""
    for name in (
        "OUNCE_DIR",
        "OUNCE_MODE",
        "OUNCE_PROJECT",
        "OUNCE_QUIET",
        "OUNCE_CONSOLE",
        "OUNCE_STYLE",
        "OUNCE_REMOTE",
    ):
        monkeypatch.delenv(name, raising=False)
    ounce.finish()
    yield
    ounce.finish()


@pytest.fixture
def store(tmp_path: Path) -> Path:
    return tmp_path / ".ounce"


@pytest.fixture
def start(store: Path):
    """Start a quiet run in the test's own store."""

    def _start(project: str = "tests", **kwargs):
        kwargs.setdefault("dir", store)
        kwargs.setdefault("quiet", True)
        kwargs.setdefault("system_interval", 0)
        kwargs.setdefault("capture_git", False)
        # Listing every installed package takes a moment; the tests that are
        # about it ask for it.
        kwargs.setdefault("packages", False)
        return ounce.init(project, **kwargs)

    return _start


def read_meta(run_dir: Path) -> dict:
    return json.loads((Path(run_dir) / "meta.json").read_text())


def read_jsonl(path: Path) -> list:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _number(value):
    return float(value) if isinstance(value, str) else value


def read_metrics(run_dir: Path) -> list:
    """Every log call as (step, {name: value}), in file order."""
    return [
        (record["s"], {name: _number(v) for name, v in record["m"].items()})
        for record in read_jsonl(Path(run_dir) / "metrics.jsonl")
    ]


def series(run_dir: Path, name: str) -> list:
    return [values[name] for _, values in read_metrics(run_dir) if name in values]


def cli(store: Path, *args: str) -> subprocess.CompletedProcess:
    """Run the ounce command as installed with the package."""
    import os

    # A style or store set in the developer's shell must not leak in.
    env = {k: v for k, v in os.environ.items() if not k.startswith("OUNCE_")}
    return subprocess.run(
        [sys.executable, "-m", "ounce", "--dir", str(store), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        timeout=60,
    )


def listed(store: Path) -> list:
    """`ounce ls --json`: what a reader concludes about every run."""
    result = cli(store, "ls", "--json", "--all")
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def run_script(body: str, cwd: Path, env: dict | None = None, timeout: float = 60) -> subprocess.CompletedProcess:
    """Run a Python snippet in a fresh interpreter."""
    import os

    full_env = {k: v for k, v in os.environ.items() if not k.startswith("OUNCE_")}
    full_env.update(env or {})
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(body)],
        cwd=cwd,
        env=full_env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
