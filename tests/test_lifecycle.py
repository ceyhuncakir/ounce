"""How runs start, end, resume and survive what processes do to them."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import ounce
import pytest
from conftest import cli, listed, read_jsonl, read_meta, run_script, series


def only(store: Path) -> dict:
    runs = listed(store)
    assert len(runs) == 1, runs
    return runs[0]


# -- in this process ----------------------------------------------------------


def test_finish_is_final_and_harmless_to_repeat(start):
    run = start()
    run.log({"x": 1.0})
    run.finish()
    run.finish()
    run.finish("failed", "too late to change the outcome")
    assert run.log({"x": 2.0}) == 0  # ignored, quietly
    run.event("ignored")
    run.flush()
    meta = read_meta(run.dir)
    assert meta["status"] == "finished" and "error" not in meta
    assert meta["ended"] >= meta["created"] and meta["runtime"] >= 0
    assert series(run.dir, "x") == [1.0]
    assert read_jsonl(run.dir / "events.jsonl") == []
    with pytest.raises(ValueError, match="unknown status"):
        start().finish("abandoned")


def test_a_with_block_records_how_it_ended(start):
    with start() as good:
        good.log({"x": 1})
    assert read_meta(good.dir)["status"] == "finished"

    with pytest.raises(ZeroDivisionError), start() as bad:
        bad.log({"x": 1})
        1 / 0
    meta = read_meta(bad.dir)
    assert meta["status"] == "failed" and meta["error"] == "ZeroDivisionError: division by zero"
    assert series(bad.dir, "x") == [1.0], "what was logged before the error is kept"

    with pytest.raises(KeyboardInterrupt), start() as stopped:
        raise KeyboardInterrupt
    assert read_meta(stopped.dir)["status"] == "interrupted"


def test_the_module_follows_the_current_run(start):
    assert ounce.run is None
    with pytest.raises(ounce.Error, match=r"call ounce\.init"):
        ounce.log({"x": 1})
    with pytest.raises(ounce.Error):
        ounce.config
    ounce.finish()  # nothing to finish: fine

    run = start(config={"lr": 0.1})
    assert ounce.run is run and ounce.config is run.config and ounce.summary is run.summary
    assert ounce.log({"x": 1.0}) == 0
    assert ounce.log(x=2.0, step=5) == 5
    ounce.event("via the module", level="warn", n=1)
    ounce.log_histogram("h", [1.0, 2.0])
    ounce.watch({"w": [1.0]}, every=1)
    ounce.log({"x": 3.0})
    ounce.unwatch()
    assert ounce.log_weights({"w": [1.0, 2.0]}) == 1
    ounce.config.lr = 0.2
    ounce.summary["best"] = 1
    ounce.flush()
    ounce.finish()
    assert ounce.run is None
    assert series(run.dir, "x") == [1.0, 2.0, 3.0]
    meta = read_meta(run.dir)
    assert meta["config"] == {"lr": 0.2} and meta["summary"] == {"best": 1}
    assert len(read_jsonl(run.dir / "tensors.jsonl")) == 3
    assert read_jsonl(run.dir / "events.jsonl")[0]["data"] == {"n": 1}
    with pytest.raises(AttributeError):
        ounce.does_not_exist


def test_starting_another_run_ends_the_current_one(start):
    first = start(name="first")
    second = start(name="second")
    assert ounce.run is second
    assert read_meta(first.dir)["status"] == "finished"
    assert read_meta(second.dir)["status"] == "running"
    assert first.id != second.id and first.dir.parent == second.dir.parent


def test_resuming_continues_steps_and_keeps_history(start, store):
    first = start(id="job-7", config={"lr": 0.1, "epochs": 1}, tags=["a"])
    for i in range(5):
        first.log({"loss": 5.0 - i})
    first.finish()

    with pytest.raises(ValueError, match="already exists"):
        start(id="job-7")
    with pytest.raises(ValueError, match="resume=True needs id"):
        start(resume=True)
    with pytest.raises(ounce.Error, match="no run matches"):
        start(resume="nobody")

    again = start(id="job-7", resume=True, config={"epochs": 2}, tags=["b"])
    assert again.id == "job-7" and again.step == 4
    assert again.log({"loss": 0.5}) == 5
    again.finish()
    by_name = start(resume=first.name)
    assert by_name.log({"loss": 0.25}) == 6
    by_name.finish()

    meta = read_meta(first.dir)
    assert meta["resumes"] == 2 and meta["tags"] == ["a", "b"]
    assert meta["config"] == {"lr": 0.1, "epochs": 2}
    assert series(first.dir, "loss") == [5.0, 4.0, 3.0, 2.0, 1.0, 0.5, 0.25]
    assert len(listed(store)) == 1

    fresh = start(id="job-8", resume=True)  # nothing to resume: created
    assert fresh.log({"loss": 1.0}) == 0


def test_disabled_mode_touches_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"x")
    run = ounce.init("p", mode="disabled", config={"lr": 1})
    assert run.disabled and run.dir is None and run.id == "disabled"
    assert [run.log({"x": 1}), run.log({"x": 1}), run.log({"x": 1}, step=9), run.log(x=1)] == [0, 1, 9, 10]
    assert run.step == 10
    run.config.lr = 2
    run.summary["best"] = 1
    run.event("nothing happens")
    run.log_histogram("h", [1.0])
    run.watch({"w": [1.0]}, every=1)
    run.log({"x": 1})
    assert run.log_artifact(checkpoint, name="m").name == "m"
    run.flush()
    with run:
        pass
    assert run.config == {"lr": 2}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["model.pt"], "no store was created"

    monkeypatch.setenv("OUNCE_MODE", "disabled")
    assert ounce.init("p").disabled
    with pytest.raises(ValueError, match="mode must be"):
        ounce.init("p", mode="offline")


def test_a_long_run_is_complete(start):
    run = start(flush_interval=0.05)
    count = 200_000
    for i in range(count):
        run.log({"loss": i * 0.5, "acc": i})
    run.finish()
    summary = json.loads((run.dir / "summary.json").read_text())
    assert summary["records"] == count and summary["step"] == count - 1
    assert summary["metrics"]["loss"]["count"] == count
    assert summary["metrics"]["loss"]["max"] == (count - 1) * 0.5
    assert summary["metrics_len"] == (run.dir / "metrics.jsonl").stat().st_size
    with open(run.dir / "metrics.jsonl", "rb") as f:
        assert sum(1 for _ in f) == count


def test_system_load_is_sampled(start):
    run = start(system_interval=0.2, flush_interval=0.05)
    run.log({"x": 1}, step=3)
    deadline = time.time() + 20
    samples = []
    while time.time() < deadline and len(samples) < 2:
        time.sleep(0.1)
        samples = read_jsonl(run.dir / "system.jsonl")
    run.finish()
    assert len(samples) >= 2, "no system samples appeared"
    values = samples[-1]["m"]
    assert 0 <= values["cpu"] <= 100 and 0 < values["mem"] <= 100
    assert values["mem_gb"] > 0 and values["proc/rss_gb"] > 0
    assert samples[-1]["s"] == 3
    with pytest.raises(ValueError):
        start(system_interval=-1)
    with pytest.raises(ValueError):
        start(flush_interval=0)


# -- what real processes do ---------------------------------------------------

START = """
import os, signal, sys, time
import ounce
run = ounce.init("proc", system_interval=0, capture_git=False, flush_interval=0.05)
for i in range(50):
    run.log({"loss": 50 - i})
"""


def test_a_script_that_just_ends_is_finished(tmp_path):
    result = run_script(START + "print('done')", tmp_path)
    assert result.returncode == 0, result.stderr
    store = tmp_path / ".ounce"
    assert store.is_dir(), "the store is created next to the script"
    run = only(store)
    assert run["status"] == "finished" and run["step"] == 49
    assert run["project"] == "proc"
    # One line at the start, one at the end, both on stderr.
    lines = [line for line in result.stderr.splitlines() if line.startswith("ounce: ")]
    assert len(lines) == 2, result.stderr
    assert run["name"] in lines[0] and "ounce ui" in lines[0] and str(store) in lines[0]
    assert "finished after" in lines[1] and "50 steps" in lines[1] and run["id"] in lines[1]
    assert result.stdout == "done\n"


def test_quiet_runs_print_nothing(tmp_path):
    quiet = START.replace('ounce.init("proc",', 'ounce.init("proc", quiet=True,')
    assert run_script(quiet, tmp_path).stderr == ""
    assert run_script(START, tmp_path, env={"OUNCE_QUIET": "1"}).stderr == ""


def test_an_uncaught_exception_fails_the_run(tmp_path):
    result = run_script(START + "raise ValueError('boom')", tmp_path)
    assert result.returncode == 1
    assert "Traceback" in result.stderr and "ValueError: boom" in result.stderr, "the traceback still prints"
    run = only(tmp_path / ".ounce")
    assert run["status"] == "failed" and run["step"] == 49
    meta = read_meta(Path(run["dir"]))
    assert meta["error"] == "ValueError: boom"
    assert "failed after" in result.stderr


def test_ctrl_c_interrupts_the_run(tmp_path):
    result = run_script(START + "os.kill(os.getpid(), signal.SIGINT)\ntime.sleep(30)", tmp_path)
    assert result.returncode != 0 and "KeyboardInterrupt" in result.stderr
    assert only(tmp_path / ".ounce")["status"] == "interrupted"


def test_sys_exit_counts_as_finished(tmp_path):
    result = run_script(START + "sys.exit(3)", tmp_path)
    assert result.returncode == 3
    assert only(tmp_path / ".ounce")["status"] == "finished"


def test_a_killed_process_reads_as_crashed_and_keeps_its_data(tmp_path):
    # kill -9 leaves no chance to say goodbye.
    first = tmp_path / "first"
    first.mkdir()
    result = run_script(START + "run.flush()\nos.kill(os.getpid(), signal.SIGKILL)", first)
    assert result.returncode == -signal.SIGKILL
    store = first / ".ounce"
    run = only(store)
    assert run["status"] == "crashed"
    assert run["step"] == 49 and run["metrics"]["loss"]["count"] == 50
    assert read_meta(Path(run["dir"]))["status"] == "running", "nothing rewrote the record; readers work it out"
    shown = cli(store, "show")
    assert "crashed" in shown.stdout

    # Even without an explicit flush, what was logged a moment before is on disk.
    other = tmp_path / "other"
    other.mkdir()
    result = run_script(START + "time.sleep(0.5)\nos._exit(7)", other)
    assert result.returncode == 7
    run = only(other / ".ounce")
    assert run["status"] == "crashed" and run["metrics"]["loss"]["count"] == 50

    # A crashed run can be picked up where it stopped.
    resume = f"""
    import ounce
    run = ounce.init(resume={run["id"]!r}, quiet=True, system_interval=0, capture_git=False)
    assert run.step == 49, run.step
    assert run.log({{"loss": -1}}) == 50
    """
    result = run_script(resume, other)
    assert result.returncode == 0, result.stderr
    run = only(other / ".ounce")
    assert run["status"] == "finished" and run["step"] == 50 and run["metrics"]["loss"]["last"] == -1


def test_a_live_run_cannot_be_resumed_or_silently_deleted(tmp_path):
    script = START + "print(run.id, flush=True)\nsys.stdin.read()"
    env = {k: v for k, v in os.environ.items() if not k.startswith("OUNCE_")}
    child = subprocess.Popen(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        run_id = child.stdout.readline().strip()
        store = tmp_path / ".ounce"
        assert only(store)["status"] == "running"
        with pytest.raises(ValueError, match="still being written"):
            ounce.init(resume=run_id, dir=store, quiet=True, system_interval=0, capture_git=False)
        refused = cli(store, "rm", run_id, "--yes")
        assert refused.returncode == 1 and "still running" in refused.stderr
    finally:
        child.communicate("", timeout=30)
    assert child.returncode == 0
    assert only(store)["status"] == "finished"


def test_a_forked_child_cannot_disturb_the_run(tmp_path):
    body = (
        START
        + """
run.flush()
pid = os.fork()
if pid == 0:
    # The child has a copy of the run but must not write to it or end it.
    # It has no writer thread either: without care, logging more than the
    # queue holds would block the child forever.
    for i in range(20000):
        run.log({"loss": 999})
    run.event("from the child")
    assert ounce.run is None
    try:
        ounce.log({"loss": 998})
    except ounce.Error:
        pass
    sys.exit(0)  # runs the child's exit handlers too
_, status = os.waitpid(pid, 0)
assert os.WEXITSTATUS(status) == 0, status
import json
meta = json.load(open(run.dir / "meta.json"))
assert meta["status"] == "running", "the child's exit left the run alone"
run.log({"loss": -1})
run.finish()
print("parent done")
"""
    )
    result = run_script(body, tmp_path, timeout=30)
    assert result.returncode == 0, result.stderr
    assert "parent done" in result.stdout
    run = only(tmp_path / ".ounce")
    assert run["status"] == "finished"
    values = series(Path(run["dir"]), "loss")
    assert values == [float(50 - i) for i in range(50)] + [-1.0]
    assert read_jsonl(Path(run["dir"]) / "events.jsonl") == []
    assert result.stderr.count("finished after") == 1, "only the parent announces the end"


def test_worker_processes_do_not_hang_or_interfere(tmp_path):
    # As any script using worker processes must be written: the work at the
    # top level, the run started under the main guard.
    body = """
import multiprocessing
import ounce

def work(i):
    return (i * 2, ounce.run is None)

if __name__ == "__main__":
    run = ounce.init("proc", system_interval=0, capture_git=False, flush_interval=0.05)
    for i in range(50):
        run.log({"loss": 50 - i})
    for method in ("fork", "spawn", "forkserver"):
        with multiprocessing.get_context(method).Pool(2) as pool:
            results = pool.map(work, range(6))
        assert [r[0] for r in results] == [0, 2, 4, 6, 8, 10], results
        assert all(r[1] for r in results), "workers have no current run"
        run.log({"loss": -1})
    print("ok")
"""
    script = tmp_path / "pool.py"
    script.write_text(body)
    env = {k: v for k, v in os.environ.items() if not k.startswith("OUNCE_")}
    result = subprocess.run(
        [sys.executable, str(script)], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"
    runs = listed(tmp_path / ".ounce")
    assert len(runs) == 1
    assert runs[0]["status"] == "finished" and runs[0]["metrics"]["loss"]["count"] == 53
    assert result.stderr.count("finished after") == 1, "no worker announced or ended the run"


def test_ctrl_c_stops_a_follow_at_once(tmp_path, start, store):
    run = start()
    run.log({"loss": 1.0})
    run.flush()
    follower = subprocess.Popen(
        [sys.executable, "-m", "ounce", "--dir", str(store), "history", "--follow"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert "loss=1" in follower.stdout.readline()
        follower.send_signal(signal.SIGINT)
        follower.wait(timeout=5)
    finally:
        follower.kill()
    assert follower.returncode == -signal.SIGINT, "stopped by the signal, not after a delay"
    assert "Traceback" not in follower.stderr.read()
    run.finish()
