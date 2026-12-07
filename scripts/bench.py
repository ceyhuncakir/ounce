"""Measure what logging costs a training loop, and how fast runs read back.

    python scripts/bench.py [--steps 1000000] [--dir /somewhere/on/disk]

Prints the cost of one `run.log` call, the size on disk, and how long the
command line takes to list, show, plot and export the run.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import ounce


def timed(label: str, command: list[str]) -> float:
    best = float("inf")
    for _ in range(3):
        started = time.perf_counter()
        result = subprocess.run(command, capture_output=True)
        best = min(best, time.perf_counter() - started)
        if result.returncode != 0:
            sys.exit(f"{label} failed: {result.stderr.decode()}")
    print(f"  {label:<34} {best * 1000:8.1f} ms")
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument(
        "--dir", type=Path, default=None, help="where to put the store (default: a temporary directory)"
    )
    parser.add_argument("--ounce", default=None, help="path to a native ounce binary to time as well")
    args = parser.parse_args()

    root = args.dir or Path(tempfile.mkdtemp(prefix="ounce-bench-"))
    store = root / ".ounce"
    shutil.rmtree(store, ignore_errors=True)
    steps = args.steps

    # What the loop costs with no logging at all.
    started = time.perf_counter()
    for step in range(steps):
        _ = {"train/loss": step * 0.5, "train/acc": step * 0.25, "lr": 1e-3}
    loop = time.perf_counter() - started

    run = ounce.init("bench", dir=store, quiet=True, system_interval=0, capture_git=False)
    started = time.perf_counter()
    for step in range(steps):
        run.log({"train/loss": step * 0.5, "train/acc": step * 0.25, "lr": 1e-3})
    logging = time.perf_counter() - started
    started = time.perf_counter()
    run.finish()
    draining = time.perf_counter() - started

    disabled = ounce.init("bench", mode="disabled")
    started = time.perf_counter()
    for step in range(steps):
        disabled.log({"train/loss": step * 0.5, "train/acc": step * 0.25, "lr": 1e-3})
    off = time.perf_counter() - started
    disabled.finish()

    size = (run.dir / "metrics.jsonl").stat().st_size
    per_call = (logging - loop) / steps * 1e9
    print(f"{steps:,} calls to run.log with three metrics")
    rate = steps / logging / 1e6
    print(f"  per call                           {per_call:8.0f} ns   ({rate:.2f} M calls/s including the loop)")
    print(f"  per call, mode='disabled'          {(off - loop) / steps * 1e9:8.0f} ns")
    print(f"  finish() waited for the writer     {draining * 1000:8.1f} ms")
    print(f"  metrics.jsonl                      {size / 1e6:8.1f} MB  ({size / steps:.0f} bytes per call)")

    commands = {"python -m ounce": [sys.executable, "-m", "ounce"]}
    if args.ounce:
        commands["native ounce"] = [args.ounce]
    for name, command in commands.items():
        print(f"reading it back with {name}")
        base = [*command, "--dir", str(store)]
        timed("ls", [*base, "ls"])
        timed("show (reads every point)", [*base, "show"])
        timed("plot -m train/loss", [*base, "plot", "-m", "train/loss"])
        timed("history --csv (every row)", [*base, "history", "--csv"])
    if args.dir is None:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
