"""Where runs are stored, and the command line installed with the package."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import ounce
import pytest
from conftest import cli, listed, read_meta, run_script


def test_the_store_defaults_to_the_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run = ounce.init(quiet=True, system_interval=0, capture_git=False)
    run.finish()
    assert run.dir.parent == tmp_path / ".ounce" / "runs"
    # The project defaults to the directory's name.
    assert read_meta(run.dir)["project"] == tmp_path.name
    # The store keeps itself out of git.
    assert (tmp_path / ".ounce" / ".gitignore").read_text().strip().endswith("*")


def test_an_existing_store_above_is_reused(tmp_path, monkeypatch):
    (tmp_path / ".ounce" / "runs").mkdir(parents=True)
    deep = tmp_path / "experiments" / "sweep-3"
    deep.mkdir(parents=True)
    monkeypatch.chdir(deep)
    run = ounce.init("p", quiet=True, system_interval=0, capture_git=False)
    run.finish()
    assert run.dir.parent == tmp_path / ".ounce" / "runs"
    assert not (deep / ".ounce").exists()


def test_the_environment_and_arguments_choose_the_store(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OUNCE_DIR", str(tmp_path / "from-env"))
    monkeypatch.setenv("OUNCE_PROJECT", "from-env-project")
    by_env = ounce.init(quiet=True, system_interval=0, capture_git=False)
    by_env.finish()
    assert by_env.dir.parent == tmp_path / "from-env" / "runs"
    assert by_env.project == "from-env-project"
    # An explicit argument beats the environment.
    explicit = ounce.init("mine", dir=tmp_path / "explicit", quiet=True, system_interval=0, capture_git=False)
    explicit.finish()
    assert explicit.dir.parent == tmp_path / "explicit" / "runs" and explicit.project == "mine"
    assert not (tmp_path / ".ounce").exists()


def test_git_state_is_recorded(tmp_path):
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false", *args],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    git("init", "-q", "-b", "trunk")
    (tmp_path / "train.py").write_text("print('v1')\n")
    git("add", "train.py")
    git("commit", "-q", "-m", "first")
    commit = git("rev-parse", "HEAD")
    script = """
    import ounce
    run = ounce.init("p", quiet=True, system_interval=0)
    run.log({"x": 1})
    run.finish()
    print(run.dir)
    """
    clean = Path(run_script(script, tmp_path).stdout.strip())
    assert read_meta(clean)["git"] == {
        "commit": commit,
        "branch": "trunk",
        "dirty": False,
        "root": str(tmp_path.resolve()),
    }
    assert git("status", "--porcelain") == "", "the store ignores itself"

    (tmp_path / "train.py").write_text("print('v2')\n")
    dirty = Path(run_script(script, tmp_path).stdout.strip())
    assert read_meta(dirty)["git"] == {
        "commit": commit,
        "branch": "trunk",
        "dirty": True,
        "root": str(tmp_path.resolve()),
        "patch": True,
    }
    assert "+print('v2')" in (dirty / "code.diff").read_text()

    # Outside a repository there is simply nothing to record.
    outside = tmp_path.parent / (tmp_path.name + "-plain")
    outside.mkdir()
    plain = Path(run_script(script, outside).stdout.strip())
    assert "git" not in read_meta(plain)


def test_the_command_is_installed_with_the_package(start, store):
    run = start(name="visible", config={"lr": 0.5})
    for i in range(20):
        run.log({"loss": 1 / (i + 1)})
    run.finish()

    version = subprocess.run([sys.executable, "-m", "ounce", "--version"], capture_output=True, text=True)
    assert version.stdout.strip() == f"ounce {ounce.__version__}"

    table = cli(store, "ls")
    assert table.returncode == 0 and "visible" in table.stdout and "0.05" in table.stdout
    assert listed(store)[0]["config"] == {"lr": 0.5}
    # A chart in each drawing style: the same picture from different characters.
    plots = {
        style: cli(store, "plot", "-m", "loss", "--width", "60", "--style", style)
        for style in ("blocks", "line", "braille", "ascii")
    }
    assert all(plot.returncode == 0 for plot in plots.values())
    assert len({len(plot.stdout.splitlines()) for plot in plots.values()}) == 1
    assert any("\U0001fb00" <= c <= "\U0001fb3b" for c in plots["blocks"].stdout)
    assert "╰" in plots["line"].stdout and "─" in plots["line"].stdout
    assert any("⠀" < c <= "⣿" for c in plots["braille"].stdout)
    assert plots["ascii"].stdout.isascii() and "'" in plots["ascii"].stdout
    for plot in plots.values():
        assert "last 0.05" in plot.stdout and "20 points" in plot.stdout
    csv = cli(store, "history", "--csv").stdout.splitlines()
    assert csv[0] == "step,time,loss" and len(csv) == 21
    assert float(csv[3].split(",")[2]) == 1 / 3

    missing = cli(store.parent / "nowhere", "ls")
    assert missing.returncode == 1 and "not an ounce store" in missing.stderr
    usage = cli(store, "ls", "--no-such-flag")
    assert usage.returncode == 2

    # The script on PATH and `python -m ounce` are the same program.
    script = Path(sys.executable).parent / "ounce"
    if script.exists():
        direct = subprocess.run([str(script), "--dir", str(store), "ls", "--json"], capture_output=True, text=True)
        assert json.loads(direct.stdout)[0]["name"] == "visible"


def test_public_names_exist_and_are_documented():
    for name in ounce.__all__:
        assert hasattr(ounce, name), name
    for function in (
        ounce.init,
        ounce.log,
        ounce.Run.log,
        ounce.Run.watch,
        ounce.Run.log_artifact,
        ounce.Run.log_weights,
    ):
        assert function.__doc__ and len(function.__doc__) > 40
    assert (Path(ounce.__file__).parent / "py.typed").exists()
    assert issubclass(ounce.Error, Exception)


def test_bad_arguments_fail_before_anything_is_created(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for kwargs, error in [
        ({"id": "../escape"}, ValueError),
        ({"id": "has space"}, ValueError),
        ({"name": "  "}, ValueError),
        ({"name": "two\nlines"}, ValueError),
        ({"config": [1, 2]}, TypeError),
        ({"resume": "nothing-here"}, ounce.Error),
    ]:
        with pytest.raises(error):
            ounce.init("p", quiet=True, system_interval=0, capture_git=False, **kwargs)
        assert ounce.run is None
    runs = tmp_path / ".ounce" / "runs"
    assert not runs.exists() or list(runs.iterdir()) == []
