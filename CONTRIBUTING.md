# Contributing

Bug reports, ideas and patches are welcome. For anything larger than a fix, open an issue first so we can agree on the shape of it before you write the code.

## Setting up

You need [rustup](https://rustup.rs) (the repository pins its Rust version in `rust-toolchain.toml`, and rustup installs it on first use) and [uv](https://docs.astral.sh/uv/).

```sh
git clone https://github.com/ceyhuncakir/ounce
cd ounce
scripts/check.sh
```

`scripts/check.sh` is everything CI runs, and a change is ready when it passes. It creates `.venv` the first time. In order:

- **Format:** `cargo fmt` and `ruff format`.
- **Lint:** `cargo clippy` with warnings as errors, `ruff check`, and `mypy --strict` on the Python package. The policy is written down in `Cargo.toml` (`[workspace.lints]`) and `pyproject.toml`, with a reason next to everything that is switched off.
- **Documentation:** `cargo doc` with warnings as errors, so every link in the API docs resolves.
- **Tests:** the Rust tests, a build of the Python extension into `.venv`, and the Python tests.

To try your build by hand:

```sh
cargo run -p ounce --example demo         # record a few simulated runs into ./.ounce
cargo run -p ounce-cli -- ui              # look at them
.venv/bin/python examples/quickstart.py   # the Python side, after check.sh built it
```

## Where things are

| Path | Contents |
| --- | --- |
| `crates/ounce` | The library: store format, writer thread, reader |
| `crates/ounce-cli` | The `ounce` command and the dashboard |
| `crates/ounce-py` | The Python extension (PyO3) |
| `python/ounce` | The Python API, and `integrations/` for Hugging Face and Lightning |
| `tests` | Python tests. Rust tests sit next to the code they test, and in each crate's `tests/` |
| `docs` | The on-disk format (`FORMAT.md`), the commands and keys (`COMMANDS.md`), the Python and Rust API (`API.md`), sharing runs and the conversation behind it (`SHARING.md`) |

## What a change needs

- **A test that fails without it.** Behaviour that no test pins down tends to be broken by the next change.
- **The format stays readable.** Data files are append-only and old stores must keep reading. A change to what is written goes into `docs/FORMAT.md` in the same commit; new fields are optional, and readers ignore fields they do not know.
- **Nothing from outside becomes a path unchecked.** `ounce share`, `--remote peer:` and `ounce import` deal with another machine or with a file from one. A run id from there goes through `ounce::valid_ident`, a file name is looked up among the names the format has, and neither is joined to a directory before that. A change to the conversation of a share goes into `docs/SHARING.md` in the same commit.
- **Every drawing style.** Anything that draws must also work with `--style ascii`, where no character outside 7-bit ASCII may appear. There is a test that checks the whole dashboard for this.
- **No lint silenced without a reason.** Where a lint is wrong for a line, say why with `#[expect(..., reason = "...")]` or a `# noqa` followed by the reason. Public items of the `ounce` crate and of the Python package are documented; the build fails if one is not.
- **No new runtime requirements** on the training side. The Python package depends on nothing; frameworks are imported only by their own integration.

The tests of the framework hooks train tiny models with the real frameworks and are skipped where those are missing. To run them too:

```sh
uv pip install --python .venv/bin/python torch transformers accelerate lightning
```

## Releasing

1. Set the new version in the root `Cargo.toml`: `workspace.package.version` and the two `ounce` entries under `workspace.dependencies`. The Python package takes its version from there.
2. Add a section for it at the top of `CHANGELOG.md`, headed `## [X.Y.Z] - date`.
3. Commit, then `git tag vX.Y.Z` and `git push origin main vX.Y.Z`.

The tag starts the `release` workflow. It builds a wheel for each platform, tries every wheel on the platform it is for, and attaches them to a GitHub release whose notes are that section of the changelog. `gh workflow run release` does all of that except the release, as a rehearsal.

### Publishing to PyPI

Every version tag uploads the wheels and the source distribution to PyPI as [ounce-ml](https://pypi.org/project/ounce-ml/). Two things make that so, and a fork that wants its own package needs both:

- On pypi.org, under *Publishing*, the project names this repository's `release.yml` as a trusted publisher. PyPI then takes the workflow's word for who it is, and no token is stored anywhere.
- The repository variable `PUBLISH_TO_PYPI` is `true`. Without it the `pypi` job is skipped. The README built into the package has its links made absolute first (`scripts/absolute_links.py`), because PyPI shows it away from the repository.

### Publishing to crates.io

By hand, after the tag, with a token from crates.io (`cargo login`, once):

```sh
cargo publish -p ounce        # the library first: the command depends on it
cargo publish -p ounce-cli
```

`cargo package -p ounce -p ounce-cli` is the rehearsal: it builds both from exactly what would be uploaded. A published version cannot be replaced, only yanked.

### When a release run fails on macOS

GitHub's macOS runners are sometimes all taken, and a job that has waited 15 minutes for one is dropped, which fails the run. Nothing is wrong with the build then: `gh run rerun <run id> --failed` later picks it up where it stopped. If Apple silicon runners stay unavailable, `gh variable set MACOS_RUNNER --body macos-15-intel` makes every run use an Intel Mac instead until the variable is deleted; the wheel is the same, and the Intel half of it is the one that gets tried.
