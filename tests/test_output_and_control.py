"""What the program prints, how far along it is, how to get its code back,
and asking it to stop."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import ounce
import pytest
from conftest import cli, listed, read_jsonl, read_meta, run_script


def output_of(run_dir: Path) -> list:
    return [(bool(o.get("err")), o["text"]) for o in read_jsonl(Path(run_dir) / "output.jsonl")]


# ---------------------------------------------------------------------------
# Printed output
# ---------------------------------------------------------------------------


def test_what_the_program_prints_is_kept(start, capsys):
    before = (sys.stdout, sys.stderr)
    run = start()
    assert sys.stdout is not before[0] and sys.stderr is not before[1]
    print("epoch 1 of 2")
    print("loss", 0.25, end="")
    print(" (best so far)")
    print("careful", file=sys.stderr)
    sys.stdout.writelines(["a\n", "b\n"])
    # A progress bar redraws its line; only the last state is a line.
    for done in (1, 2, 3):
        sys.stderr.write(f"\r{done}/3 [{'#' * done}]")
        sys.stderr.flush()
    sys.stderr.write("\n")
    print("no newline at the end", end="")
    run.finish()

    assert (sys.stdout, sys.stderr) == before, "the streams are given back"
    assert output_of(run.dir) == [
        (False, "epoch 1 of 2"),
        (False, "loss 0.25 (best so far)"),
        (True, "careful"),
        (False, "a"),
        (False, "b"),
        (True, "3/3 [###]"),
        (False, "no newline at the end"),
    ]
    times = [o["t"] for o in read_jsonl(run.dir / "output.jsonl")]
    assert times == sorted(times) and abs(times[0] - time.time()) < 60
    # Nothing was swallowed on the way: the terminal got all of it too.
    seen = capsys.readouterr()
    assert "epoch 1 of 2\nloss 0.25 (best so far)\na\nb\n" in seen.out
    assert "careful" in seen.err and "\r3/3 [###]" in seen.err
    # After the run, printing is just printing.
    print("after")
    assert len(output_of(run.dir)) == 7


def test_the_stand_in_stream_behaves_like_the_real_one(start):
    real = sys.stdout
    run = start()
    tee = sys.stdout
    # Libraries ask streams about themselves; the answers are the real ones.
    assert tee.isatty() == real.isatty()
    assert tee.encoding == real.encoding
    assert tee.write("12345") == 5
    tee.flush()
    for attribute in ("fileno", "buffer", "errors", "name"):
        assert hasattr(tee, attribute) == hasattr(real, attribute)
    assert not hasattr(tee, "no_such_thing")
    run.finish()
    assert output_of(run.dir) == [(False, "12345")]


def test_capture_can_be_switched_off(start, monkeypatch):
    before = (sys.stdout, sys.stderr)
    run = start(console=False)
    assert (sys.stdout, sys.stderr) == before
    print("not kept")
    run.finish()
    assert not (run.dir / "output.jsonl").exists()

    monkeypatch.setenv("OUNCE_CONSOLE", "0")
    run = start()
    assert (sys.stdout, sys.stderr) == before
    run.finish()
    # Asking for it wins over the environment.
    run = start(console=True)
    print("kept")
    run.finish()
    assert output_of(run.dir) == [(False, "kept")]


def test_a_stream_wrapped_again_later_is_left_alone(start):
    class Shout:
        def __init__(self, stream):
            self.stream = stream

        def write(self, text):
            return self.stream.write(text.upper())

        def __getattr__(self, name):
            return getattr(self.stream, name)

    real = sys.stdout
    run = start()
    wrapper = Shout(sys.stdout)
    sys.stdout = wrapper
    try:
        print("through both")
        run.finish()
        # Taking the tee out would cut the newcomer off from the terminal.
        assert sys.stdout is wrapper
        print("still printing")
    finally:
        sys.stdout = real
    assert output_of(run.dir) == [(False, "THROUGH BOTH")]


def test_a_crash_leaves_its_traceback_in_the_output(tmp_path):
    result = run_script(
        """
        import ounce
        run = ounce.init("proc", system_interval=0, capture_git=False, packages=False)
        print("about to fail")
        def train():
            raise ValueError("loss is not a number")
        train()
        """,
        tmp_path,
    )
    assert result.returncode == 1
    # The terminal shows the traceback as it always would, once.
    assert result.stderr.count("ValueError: loss is not a number") == 1
    (run_dir,) = (tmp_path / ".ounce" / "runs").iterdir()
    assert read_meta(run_dir)["status"] == "failed"
    lines = output_of(run_dir)
    assert lines[0] == (False, "about to fail")
    errors = [text for err, text in lines if err]
    assert errors[0] == "Traceback (most recent call last):"
    assert errors[-1] == "ValueError: loss is not a number"
    assert any("in train" in text for text in errors)
    # ounce's own start and end lines are not the program's output.
    assert not any(text.startswith("ounce:") for _, text in lines)
    assert result.stderr.count("ounce: ") == 2


def test_a_with_block_keeps_its_traceback_too(start):
    with pytest.raises(RuntimeError), start() as run:
        print("inside")
        raise RuntimeError("gave up")
    lines = output_of(run.dir)
    assert lines[0] == (False, "inside")
    assert (True, "Traceback (most recent call last):") in lines
    assert lines[-1] == (True, "RuntimeError: gave up")
    assert read_meta(run.dir)["error"] == "RuntimeError: gave up"


def test_a_forked_child_prints_without_being_recorded(tmp_path):
    result = run_script(
        """
        import os, sys, ounce
        run = ounce.init("proc", system_interval=0, capture_git=False, packages=False, quiet=True)
        print("parent before")
        sys.stdout.flush()
        pid = os.fork()
        if pid == 0:
            print("from the child")
            sys.stdout.flush()
            os._exit(0)
        os.waitpid(pid, 0)
        print("parent after")
        """,
        tmp_path,
    )
    assert result.returncode == 0, result.stderr
    assert "from the child" in result.stdout
    (run_dir,) = (tmp_path / ".ounce" / "runs").iterdir()
    # (Python itself warns on stderr about forking with threads, and that
    # warning is output like any other; what matters is the child's line.)
    printed = [text for err, text in output_of(run_dir) if not err]
    assert printed == ["parent before", "parent after"]


def test_logs_prints_the_output_back(tmp_path, store):
    result = run_script(
        """
        import sys, ounce
        run = ounce.init("proc", name="noisy", system_interval=0, capture_git=False, packages=False, quiet=True)
        for i in range(5):
            print(f"line {i}")
        print("\\x1b[31mred alert\\x1b[0m", file=sys.stderr)
        """,
        tmp_path,
    )
    assert result.returncode == 0, result.stderr
    logs = cli(store, "logs")
    assert logs.returncode == 0
    # Piped: the program's colours are taken out.
    assert logs.stdout.splitlines() == [f"line {i}" for i in range(5)] + ["red alert"]
    assert cli(store, "logs", "noisy", "-n", "2").stdout.splitlines() == ["line 4", "red alert"]
    assert cli(store, "logs", "--stderr").stdout == "red alert\n"
    assert cli(store, "logs", "--stdout", "-n", "1").stdout == "line 4\n"
    assert "\x1b[31mred alert\x1b[0m" in cli(store, "--color", "always", "logs").stdout
    timed = cli(store, "output", "-t", "-n", "1").stdout
    assert timed[2] == ":" and timed[5] == ":" and timed.rstrip().endswith("red alert")
    records = [json.loads(line) for line in cli(store, "logs", "--json", "-a").stdout.splitlines()]
    assert len(records) == 6 and records[-1] == {"t": records[-1]["t"], "err": True, "text": "\x1b[31mred alert\x1b[0m"}
    # The last lines are part of what `show` says about a run.
    shown = cli(store, "show").stdout
    assert "output (last 5 of 6 lines; ounce logs for all)" in shown and "  red alert" in shown
    assert json.loads(cli(store, "show", "--json").stdout)["output_lines"] == 6


def test_logs_says_when_there_is_nothing(start, store):
    run = start(console=False)
    run.finish()
    assert "no output recorded" in cli(store, "logs").stdout
    run = start()
    run.finish()
    assert "nothing printed" in cli(store, "logs").stdout or "no output recorded" in cli(store, "logs").stdout


# ---------------------------------------------------------------------------
# Progress
# ---------------------------------------------------------------------------


def test_a_total_gives_progress_speed_and_time_left(start, store):
    run = start(total_steps=200, flush_interval=0.01)
    assert run.total_steps == 200
    for _ in range(50):
        run.log({"loss": 1.0})
        time.sleep(0.01)
    run.flush()
    (seen,) = listed(store)
    assert seen["total_steps"] == 200 and seen["progress"] == 0.25
    assert 20 < seen["steps_per_second"] < 110
    assert 0 < seen["eta"] <= 150 / seen["steps_per_second"]
    table = cli(store, "ls").stdout.splitlines()
    assert "DONE" in table[0] and "LEFT" in table[0] and " 25% " in table[1]
    shown = cli(store, "show").stdout
    assert "progress  25% of 200 steps" in shown and "steps/s" in shown and "(done around " in shown

    # The total can be corrected along the way.
    run.total_steps = 100
    run.flush()
    assert listed(store)[0]["progress"] == 0.5
    with pytest.raises(ValueError):
        run.total_steps = -1
    run.finish()
    (seen,) = listed(store)
    assert seen["eta"] is None and seen["progress"] == 0.5
    assert "LEFT" not in cli(store, "ls").stdout

    with pytest.raises(ValueError):
        start(total_steps=-5)
    # Without a total there is no progress to show.
    run = start()
    run.log({"loss": 1.0})
    run.finish()
    assert run.total_steps is None
    assert listed(store)[0]["progress"] is None


# ---------------------------------------------------------------------------
# Stopping
# ---------------------------------------------------------------------------

LOOP = """
    import time, ounce
    run = ounce.init("proc", name="{name}", system_interval=0, capture_git=False, packages=False,
                     flush_interval=0.05)
    for step in range(100000):
        run.log({{"loss": 1.0}})
        time.sleep(0.01)
        if {check}:
            print("saving a checkpoint at step", step)
            break
    print("reason:", run.stop_reason)
"""


def wait_until_running(store: Path, name: str) -> None:
    deadline = time.time() + 20
    while time.time() < deadline:
        if store.exists() and any(r["name"] == name and r["step"] is not None for r in listed(store)):
            return
        time.sleep(0.05)
    raise AssertionError(f"{name} never started")


def test_a_run_stops_cleanly_when_asked(tmp_path, store):
    script = LOOP.format(name="patient", check="run.should_stop()")
    process = subprocess.Popen(
        [sys.executable, "-c", __import__("textwrap").dedent(script)],
        cwd=tmp_path,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env={k: v for k, v in os.environ.items() if not k.startswith("OUNCE_")},
    )
    try:
        wait_until_running(store, "patient")
        stopped = cli(store, "stop", "patient", "-m", "validation loss is flat", "--wait", "--timeout", "30")
        assert stopped.returncode == 0, stopped.stderr
        assert "asked patient" in stopped.stdout and "patient stopped at step" in stopped.stdout
        out, err = process.communicate(timeout=30)
    finally:
        process.kill()
    # The program ended by itself, having done what it wanted to do first.
    assert process.returncode == 0
    assert "saving a checkpoint at step" in out
    assert "reason: validation loss is flat" in out
    assert "patient stopped after" in err, err

    (seen,) = listed(store)
    assert seen["status"] == "stopped"
    events = read_jsonl(Path(seen["dir"]) / "events.jsonl")
    assert [(e["level"], e["msg"], e["data"]) for e in events] == [
        ("warn", "stop requested", {"reason": "validation loss is flat"})
    ]
    assert "stopped" in cli(store, "ls", "-s", "stopped").stdout
    # It is over: there is nothing left to stop.
    again = cli(store, "stop", "patient")
    assert again.returncode == 1 and "is not running: it was stopped" in again.stderr


def test_a_program_that_never_asks_is_not_stopped(tmp_path, store):
    script = LOOP.format(name="deaf", check="step >= 150")
    process = subprocess.Popen(
        [sys.executable, "-c", __import__("textwrap").dedent(script)],
        cwd=tmp_path,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env={k: v for k, v in os.environ.items() if not k.startswith("OUNCE_")},
    )
    try:
        wait_until_running(store, "deaf")
        asked = cli(store, "stop", "deaf")
        assert asked.returncode == 0 and "run.should_stop()" in asked.stdout
        assert "asked to stop" in cli(store, "show", "deaf").stdout
        waited = cli(store, "stop", "deaf", "--wait", "--timeout", "1")
        assert waited.returncode == 1 and "still running after 1.0s: deaf" in waited.stderr
        process.communicate(timeout=60)
    finally:
        process.kill()
    assert process.returncode == 0
    assert listed(store)[0]["status"] == "finished"


def test_stop_and_progress_when_tracking_is_off():
    run = ounce.init(mode="disabled", total_steps=10)
    assert run.should_stop() is False and run.stop_reason is None
    assert ounce.should_stop() is False
    run.total_steps = 20
    assert run.total_steps == 20
    print("printing is untouched")
    run.finish()
    assert ounce.should_stop() is False, "no run, nothing to stop"


# ---------------------------------------------------------------------------
# Getting the code and the packages back
# ---------------------------------------------------------------------------


def git(cwd: Path, *args: str) -> str:
    result = subprocess.run(
        [
            "git",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "-c",
            "init.defaultBranch=main",
            "-c",
            "commit.gpgsign=false",
            *args,
        ],
        cwd=cwd,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


TRAIN = """
import sys, ounce
run = ounce.init("proc", name="tracked", system_interval=0, quiet=True)
run.log({"lr": LR})
"""


def test_reproduce_brings_back_code_packages_and_command(tmp_path):
    repo = tmp_path / "project"
    repo.mkdir()
    git(repo, "init", "-q")
    (repo / "train.py").write_text(TRAIN.replace("LR", "0.1"))
    git(repo, "add", "train.py")
    git(repo, "commit", "-q", "-m", "first")
    commit = git(repo, "rev-parse", "HEAD").strip()
    # What actually runs is not what was committed.
    (repo / "train.py").write_text(TRAIN.replace("LR", "0.003"))
    (repo / "scratch notes.txt").write_text("untracked\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith("OUNCE_")}
    ran = subprocess.run(
        [sys.executable, "train.py", "--epochs", "3", "two words"], cwd=repo, env=env, capture_output=True, text=True
    )
    assert ran.returncode == 0, ran.stderr

    store = repo / ".ounce"
    (run_dir,) = (store / "runs").iterdir()
    meta = read_meta(run_dir)
    assert meta["git"]["commit"] == commit and meta["git"]["dirty"] and meta["git"]["patch"]
    assert meta["git"]["untracked"] == ["scratch notes.txt"]
    assert meta["env"]["executable"] == sys.executable

    script = cli(store, "reproduce").stdout
    lines = [line.split("  #")[0] for line in script.splitlines()]
    assert f"cd {repo}" in lines
    assert f"git checkout {commit}" in lines
    assert f"git apply {run_dir / 'code.diff'}" in lines
    assert f"pip install -r {run_dir / 'requirements.txt'}" in lines
    assert lines[-4].endswith("train.py --epochs 3 'two words'"), script
    assert "1 file git was not tracking" in script and "scratch notes.txt" in script
    # Everything that is not a command is a comment: the output is a script.
    for line in script.splitlines():
        assert not line or line.startswith(("#", "cd ", "git ", "pip ")) or "train.py" in line, line

    # The patch turns a fresh checkout into exactly what ran.
    patch = cli(store, "reproduce", "tracked", "--diff").stdout
    fresh = tmp_path / "fresh"
    git(tmp_path, "clone", "-q", str(repo), str(fresh))
    git(fresh, "checkout", "-q", commit)
    applied = subprocess.run(["git", "apply"], cwd=fresh, input=patch, capture_output=True, text=True)
    assert applied.returncode == 0, applied.stderr
    assert (fresh / "train.py").read_text() == TRAIN.replace("LR", "0.003")

    # The packages, in the form pip reads.
    packages = cli(store, "reproduce", "--packages").stdout.splitlines()
    assert packages == sorted(packages, key=lambda line: line.split("==")[0].lower().replace("_", "-"))
    names = {line.split("==")[0].lower() for line in packages}
    assert {"ounce-ml", "pytest", "numpy"} <= names, names
    assert all("==" in line and " " not in line for line in packages)
    assert f"ounce-ml=={ounce.__version__}" in packages


def test_a_failure_to_record_never_breaks_printing():
    import io

    real = io.StringIO()

    def broken(text):
        raise RuntimeError("the run is gone")

    tee = ounce._Tee(real, broken)
    assert tee.write("still printed\n") == len("still printed\n")
    tee.writelines(["a\n", "b\n"])
    assert real.getvalue() == "still printed\na\nb\n"


def test_a_script_started_from_elsewhere_still_records_its_code(tmp_path):
    repo = tmp_path / "project"
    repo.mkdir()
    git(repo, "init", "-q")
    (repo / "train.py").write_text(TRAIN.replace("LR", "0.1"))
    git(repo, "add", "train.py")
    git(repo, "commit", "-q", "-m", "first")
    commit = git(repo, "rev-parse", "HEAD").strip()
    elsewhere = tmp_path / "scratch"
    elsewhere.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith("OUNCE_")}
    ran = subprocess.run(
        [sys.executable, str(repo / "train.py")], cwd=elsewhere, env=env, capture_output=True, text=True
    )
    assert ran.returncode == 0, ran.stderr
    (run_dir,) = (elsewhere / ".ounce" / "runs").iterdir()
    meta = read_meta(run_dir)
    assert meta["cwd"] == str(elsewhere)
    assert meta["git"]["commit"] == commit and meta["git"]["root"] == str(repo)
    script = cli(elsewhere / ".ounce", "reproduce").stdout
    assert f"git checkout {commit}" in script and f"cd {elsewhere}  " in script, script


def test_reproduce_says_what_it_cannot_bring_back(start, store):
    run = start(name="bare")  # no git, no packages
    run.finish()
    script = cli(store, "reproduce").stdout
    assert "Not recorded, so not brought back:" in script
    assert "the code:" in script and "the installed packages" in script
    assert "git checkout" not in script and "pip install" not in script
    for flag in ("--diff", "--packages"):
        refused = cli(store, "reproduce", flag)
        assert refused.returncode == 1 and "bare" in refused.stderr


def test_the_package_list_is_written_even_by_the_shortest_script(tmp_path):
    result = run_script(
        """
        import ounce
        ounce.init("proc", system_interval=0, capture_git=False, quiet=True)
        """,
        tmp_path,
    )
    assert result.returncode == 0, result.stderr
    (run_dir,) = (tmp_path / ".ounce" / "runs").iterdir()
    assert f"ounce-ml=={ounce.__version__}\n" in (run_dir / "requirements.txt").read_text()
    result = run_script(
        """
        import ounce
        ounce.init("proc", system_interval=0, capture_git=False, quiet=True, packages=False, name="without")
        """,
        tmp_path,
    )
    without = [d for d in (tmp_path / ".ounce" / "runs").iterdir() if read_meta(d)["name"] == "without"]
    assert not (without[0] / "requirements.txt").exists()
