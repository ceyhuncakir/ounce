//! `ounce reproduce`: how to get back to the state a run was started from.
//!
//! What it prints is a shell script, with the explanations as comments, so
//! that it can be read, or saved and run.

use std::fs;

use anyhow::{Result, bail};

use crate::Ctx;
use crate::cli::ReproduceArgs;
use crate::fmt;

/// An argument as a shell would need it typed.
pub(crate) fn shell_quote(arg: &str) -> String {
    let plain = !arg.is_empty()
        && arg
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || "_@%+=:,./-".contains(c));
    if plain {
        arg.to_owned()
    } else {
        format!("'{}'", arg.replace('\'', r"'\''"))
    }
}

pub fn reproduce(ctx: &mut Ctx<'_>, args: &ReproduceArgs) -> Result<()> {
    let run = ctx.run_or_latest(args.run.as_deref())?;
    let meta = &run.meta;
    let patch_saved = meta.git.as_ref().is_some_and(|g| g.patch) && run.diff_path().is_file();

    if args.diff {
        if !patch_saved {
            bail!(
                "no uncommitted changes were saved for {} ({})",
                meta.name,
                meta.id
            );
        }
        let patch = fs::read(run.diff_path())?;
        ctx.out.write_all(&patch)?;
        return Ok(());
    }
    let packages = fs::read_to_string(run.packages_path()).ok();
    if args.packages {
        let Some(packages) = packages else {
            bail!(
                "no package list was recorded for {} ({})",
                meta.name,
                meta.id
            );
        };
        write!(ctx.out, "{packages}")?;
        return Ok(());
    }

    let note = |text: &str| ctx.style.dim(&format!("# {text}"));
    let mut lines: Vec<String> = vec![
        note(&format!(
            "How to get back to what {} ({}) ran, started {}{}",
            meta.name,
            meta.id,
            fmt::datetime(meta.created),
            if meta.host.is_empty() {
                String::new()
            } else {
                format!(" on {}", meta.host)
            }
        )),
        String::new(),
    ];
    // What cannot be brought back, said at the end.
    let mut gaps: Vec<String> = Vec::new();

    // The code.
    match &meta.git {
        Some(git) => {
            if !git.remote.is_empty() {
                lines.push(note(&format!("the code is {}", git.remote)));
            }
            if !git.root.is_empty() {
                lines.push(format!("cd {}", shell_quote(&git.root)));
            }
            let branch = if git.branch.is_empty() || git.branch == "HEAD" {
                String::new()
            } else {
                format!("  {}", note(&format!("was on {}", git.branch)))
            };
            lines.push(format!("git checkout {}{branch}", git.commit));
            if patch_saved {
                lines.push(format!(
                    "git apply {}  {}",
                    shell_quote(&run.diff_path().to_string_lossy()),
                    note("the uncommitted changes of the time")
                ));
            } else if git.dirty {
                gaps.push(if git.patch_note.is_empty() {
                    "there were uncommitted changes, and they were not saved".to_owned()
                } else {
                    git.patch_note.clone()
                });
            }
            if !git.untracked.is_empty() {
                let shown: Vec<&str> = git.untracked.iter().take(5).map(String::as_str).collect();
                let more = git.untracked.len() - shown.len();
                gaps.push(format!(
                    "{} file{} git was not tracking, whose contents are not recorded: {}{}",
                    git.untracked.len(),
                    if git.untracked.len() == 1 { "" } else { "s" },
                    shown.join(", "),
                    if more > 0 {
                        format!(" and {more} more")
                    } else {
                        String::new()
                    }
                ));
            }
        }
        None => gaps.push(
            "the code: the run was not started inside a git repository (or git was not recorded)"
                .to_owned(),
        ),
    }

    // The packages.
    let python = meta.env.get("python").and_then(|v| v.as_str());
    match &packages {
        Some(packages) => {
            let count = packages.lines().filter(|l| !l.trim().is_empty()).count();
            lines.push(format!(
                "pip install -r {}  {}",
                shell_quote(&run.packages_path().to_string_lossy()),
                note(&format!(
                    "{count} package{}{}",
                    if count == 1 { "" } else { "s" },
                    python
                        .map(|v| format!(", for Python {v}"))
                        .unwrap_or_default()
                ))
            ));
        }
        None => gaps.push("the installed packages".to_owned()),
    }

    // The command.
    let git_root = meta.git.as_ref().map(|g| g.root.as_str()).unwrap_or("");
    if !meta.cwd.is_empty() && meta.cwd != git_root {
        lines.push(format!(
            "cd {}  {}",
            shell_quote(&meta.cwd),
            note("where it was started")
        ));
    }
    if meta.command.is_empty() {
        gaps.push("the command line".to_owned());
    } else {
        let command: Vec<String> = meta.command.iter().map(|a| shell_quote(a)).collect();
        lines.push(command.join(" "));
    }

    if !gaps.is_empty() {
        lines.push(String::new());
        lines.push(note("Not recorded, so not brought back:"));
        for gap in gaps {
            lines.push(note(&format!("  {gap}")));
        }
    }
    if meta.resumes > 0 {
        lines.push(String::new());
        lines.push(note(&format!(
            "The run was resumed {} time{}; this is the state of its last start.",
            meta.resumes,
            if meta.resumes == 1 { "" } else { "s" }
        )));
    }
    for line in lines {
        writeln!(ctx.out, "{line}")?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arguments_are_quoted_only_when_a_shell_needs_it() {
        assert_eq!(shell_quote("train.py"), "train.py");
        assert_eq!(shell_quote("--lr=0.001"), "--lr=0.001");
        assert_eq!(shell_quote("/data/set-1/a_b.txt"), "/data/set-1/a_b.txt");
        assert_eq!(shell_quote("two words"), "'two words'");
        assert_eq!(shell_quote("it's"), r"'it'\''s'");
        assert_eq!(shell_quote(""), "''");
        assert_eq!(shell_quote("$HOME"), "'$HOME'");
        assert_eq!(shell_quote("a;rm -rf x"), "'a;rm -rf x'");
        assert_eq!(shell_quote("*.pt"), "'*.pt'");
    }
}
