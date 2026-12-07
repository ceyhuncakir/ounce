"""Try an installed ounce end to end, with nothing but the standard library.

    python scripts/smoke.py

The release workflow runs this on every platform it builds a wheel for,
against that wheel. It records a run in a temporary directory, reads it
back through the command line, and stops a second, live run from the
outside. Any failure ends it with a message and a non-zero exit.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

TRAIN = """
import sys
import ounce

run = ounce.init(project="smoke", name="first", config={"lr": 0.1, "seed": 3}, total_steps=50, system_interval=0)
for step in range(50):
    run.log({"loss": 1 / (step + 1), "epoch": step // 10})
print("half way")
print("a warning", file=sys.stderr)
run.event("training done", steps=50)
with open("model.bin", "wb") as file:
    file.write(bytes(range(256)))
run.log_artifact("model.bin", name="model", aliases=["best"])
run.summary["best"] = 0.02
run.finish()
"""

LIVE = """
import time
import ounce

run = ounce.init(project="smoke", name="live", total_steps=100_000, system_interval=0, quiet=True)
deadline = time.time() + 120
while time.time() < deadline:
    run.log({"loss": 1.0})
    time.sleep(0.02)
    if run.should_stop():
        print("stopping:", run.stop_reason)
        break
"""


def fail(message: str) -> None:
    sys.exit(f"smoke test failed: {message}")


def check(condition: bool, message: str) -> None:
    if not condition:
        fail(message)


def main() -> None:
    work = Path(tempfile.mkdtemp(prefix="ounce-smoke-"))
    env = {key: value for key, value in os.environ.items() if not key.startswith("OUNCE_")}
    env["PYTHONIOENCODING"] = "utf-8"

    def ounce(*args: str, ok: bool = True) -> str:
        result = subprocess.run(
            [sys.executable, "-m", "ounce", "--color", "never", *args],
            cwd=work,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=120,
        )
        if ok and result.returncode != 0:
            fail(f"ounce {' '.join(args)} exited with {result.returncode}:\n{result.stdout}\n{result.stderr}")
        return result.stdout

    def runs() -> dict:
        return {run["name"]: run for run in json.loads(ounce("ls", "--json", "-a"))}

    # A whole run, in a process of its own.
    (work / "train.py").write_text(TRAIN)
    trained = subprocess.run(
        [sys.executable, "train.py"], cwd=work, env=env, capture_output=True, text=True, timeout=120
    )
    check(trained.returncode == 0, f"the training script failed:\n{trained.stdout}\n{trained.stderr}")
    check(
        "half way" in trained.stdout and "a warning" in trained.stderr,
        "what the script printed did not reach its own streams",
    )

    first = runs()["first"]
    check(first["status"] == "finished", f"status is {first['status']}")
    check(first["step"] == 49 and first["total_steps"] == 50 and first["progress"] == 1.0, f"progress: {first}")
    check(first["config"] == {"lr": 0.1, "seed": 3}, f"config: {first['config']}")
    check(first["metrics"]["loss"]["last"] == 1 / 50, f"last loss: {first['metrics']['loss']}")
    check(first["metrics"]["loss"]["count"] == 50, "not every log call was kept")

    printed = ounce("logs", "first")
    check("half way" in printed and "a warning" in printed, f"console output was not kept:\n{printed}")
    check("a warning" not in ounce("logs", "first", "--stdout"), "--stdout shows standard error")
    check("training done" in ounce("events", "first"), "the event is missing")
    check(
        len(ounce("history", "first", "--csv").strip().splitlines()) == 51, "history --csv is not 50 rows and a header"
    )
    check("first" in ounce("show", "first"), "show does not describe the run")

    chart = ounce("--style", "ascii", "plot", "first", "-m", "loss", "--width", "60", "--height", "8")
    check("loss" in chart and chart.isascii() and "|" in chart, f"no ASCII chart:\n{chart}")
    blocks = ounce("--style", "blocks", "plot", "first", "-m", "loss", "--width", "60", "--height", "8")
    check(not blocks.isascii(), "the default style drew nothing but ASCII")

    check("model" in ounce("artifacts", "first"), "the artifact is not listed")
    ounce("get", "model:best", "-r", "first", "-o", "fetched.bin")
    check((work / "fetched.bin").read_bytes() == bytes(range(256)), "the artifact came back different")
    check("train.py" in ounce("reproduce", "first"), "reproduce does not give the command")

    # The console script, where the environment put one on the PATH.
    script = shutil.which("ounce")
    if script:
        version = subprocess.run([script, "--version"], capture_output=True, text=True, timeout=60)
        check(version.returncode == 0 and version.stdout.startswith("ounce "), f"`ounce --version`: {version}")

    # A run that is still going: seen as running, then stopped from outside.
    (work / "live.py").write_text(LIVE)
    live = subprocess.Popen(
        [sys.executable, "live.py"], cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    try:
        deadline = time.time() + 60
        while True:
            seen = runs().get("live")
            if seen and seen["status"] == "running" and (seen["step"] or 0) > 5:
                break
            if live.poll() is not None:  # reading its output would wait for it to end
                fail(f"the live run ended early:\n{live.stdout.read()}")
            check(time.time() < deadline, f"the live run never showed as running: {seen}")
            time.sleep(0.2)
        ounce("stop", "live", "-m", "smoke test", "--wait", "--timeout", "60")
        output, _ = live.communicate(timeout=60)
    finally:
        if live.poll() is None:
            live.kill()
    check(live.returncode == 0, f"the live run exited with {live.returncode}:\n{output}")
    check("stopping: smoke test" in output, f"the reason did not arrive:\n{output}")
    check(runs()["live"]["status"] == "stopped", f"status after stop: {runs()['live']['status']}")
    check("stopping: smoke test" in ounce("logs", "live"), "the last line was not kept")
    check(
        "not running"
        in subprocess.run(
            [sys.executable, "-m", "ounce", "stop", "live"],
            cwd=work,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        ).stderr,
        "stopping a stopped run is not refused",
    )

    import ounce as installed

    shutil.rmtree(work, ignore_errors=True)
    where = f"{platform.system()} {platform.machine()}, Python {platform.python_version()}"
    print(f"ounce {installed.__version__} works on {where}")


if __name__ == "__main__":
    main()
