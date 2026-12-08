//! The command line's shape: every command, flag and help text.

use std::path::PathBuf;

use clap::{Args, Parser, Subcommand, ValueEnum};

use crate::glyphs::Look;

#[derive(Parser, Debug)]
#[command(
    name = "ounce",
    version,
    about = "Track machine learning runs in plain files and read them in the terminal.",
    long_about = "Track machine learning runs in plain files and read them in the terminal.\n\n\
        Runs are recorded by the ounce library (Python or Rust) into a .ounce directory.\n\
        This command lists, compares and plots them. There is no server and no account.",
    after_help = "A RUN can be: latest, @N (N-th newest), a run id or name, or a unique prefix of either.\n\
        Commands that take one run use the latest when none is given.\n\n\
        With --remote gpu:path/to/project, any command reads the runs of that machine:\n\
        they are copied over ssh with rsync, a little at a time, and read from the copy.\n\
        With --remote peer:TICKET, it reads the runs that `ounce share` hands out on a\n\
        machine you cannot log into.",
    propagate_version = true,
    max_term_width = 100
)]
pub struct Cli {
    /// Store directory [default: $`OUNCE_DIR`, else the nearest .ounce here or above]
    #[arg(short = 'd', long, global = true, value_name = "DIR")]
    pub dir: Option<PathBuf>,

    /// Read a store on another machine, as host:path, or one shared with `ounce share`, as
    /// peer:TICKET [default: $`OUNCE_REMOTE`]
    #[arg(long, global = true, value_name = "WHERE", conflicts_with = "dir")]
    pub remote: Option<String>,

    /// When to use colour
    #[arg(long, global = true, value_enum, default_value_t = ColorWhen::Auto, value_name = "WHEN")]
    pub color: ColorWhen,

    /// What charts are drawn with [default: $`OUNCE_STYLE`, else blocks]
    #[arg(long, global = true, value_enum, value_name = "STYLE")]
    pub style: Option<Look>,

    #[command(subcommand)]
    pub command: Command,
}

#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorWhen {
    Auto,
    Always,
    Never,
}

/// Which digest of a metric to show.
#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Agg {
    /// The most recent value
    #[default]
    Last,
    Min,
    Max,
    Mean,
}

#[derive(Subcommand, Debug)]
pub enum Command {
    /// List runs, newest first
    #[command(visible_alias = "list")]
    Ls(LsArgs),
    /// Show one run: metadata, config, metric digest, artifacts
    Show(ShowArgs),
    /// Plot metrics as line charts
    Plot(PlotArgs),
    /// Compare the config and results of runs side by side
    Compare(CompareArgs),
    /// Print logged metric values, oldest to newest
    #[command(visible_alias = "tail")]
    History(HistoryArgs),
    /// Print a run's events
    Events(EventsArgs),
    /// Print what a run's program printed
    #[command(visible_alias = "output")]
    Logs(LogsArgs),
    /// Show statistics of weights and gradients
    Weights(WeightsArgs),
    /// List a run's artifacts
    Artifacts(ArtifactsArgs),
    /// Copy an artifact out of the store
    Get(GetArgs),
    /// Open the live dashboard
    #[command(visible_alias = "watch")]
    Ui(UiArgs),
    /// Bring the local copy of a store on another machine up to date
    Sync(SyncArgs),
    /// Let another machine read runs, through an encrypted connection
    Share(ShareArgs),
    /// Write runs into an archive
    Export(ExportArgs),
    /// Bring runs from an archive, or from --remote, into this store
    Import(ImportArgs),
    /// Ask running runs to stop at their next opportunity
    Stop(StopArgs),
    /// Print how to get back the code, packages and command of a run
    Reproduce(ReproduceArgs),
    /// Add or remove tags on a run
    Tag(TagArgs),
    /// Set a run's notes
    Note(NoteArgs),
    /// Give a run a new name
    Rename(RenameArgs),
    /// Delete runs
    Rm(RmArgs),
    /// Delete artifact contents that no run refers to
    Gc(GcArgs),
    /// Print the directory of the store, or of a run
    Path(PathArgs),
    /// Print a shell completion script
    Completions(CompletionsArgs),
}

/// Narrow a list of runs.
#[derive(Args, Debug, Default, Clone)]
pub struct RunFilter {
    /// Only runs of this project
    #[arg(short, long)]
    pub project: Option<String>,
    /// Only runs in this state: running, finished, failed, interrupted, stopped, crashed
    #[arg(short, long)]
    pub status: Option<String>,
    /// Only runs with this tag (repeat to require several)
    #[arg(short, long)]
    pub tag: Vec<String>,
}

#[derive(Args, Debug, Default)]
pub struct LsArgs {
    #[command(flatten)]
    pub filter: RunFilter,
    /// Show at most this many runs
    #[arg(short = 'n', long, default_value_t = 20)]
    pub limit: usize,
    /// Show every run
    #[arg(short, long)]
    pub all: bool,
    /// Metric columns (names, words or globs; comma-separated or repeated)
    #[arg(short, long, value_name = "PATTERN")]
    pub metrics: Vec<String>,
    /// Config columns, by dotted key (comma-separated or repeated)
    #[arg(short, long, value_name = "KEY")]
    pub config: Vec<String>,
    /// Sort by created, name, project, status, runtime, step, or a metric (smallest first)
    #[arg(long, value_name = "KEY")]
    pub sort: Option<String>,
    /// Reverse the order
    #[arg(short, long)]
    pub reverse: bool,
    /// Which value of each metric to show
    #[arg(long, value_enum, default_value_t = Agg::Last)]
    pub agg: Agg,
    /// One row per group of runs that share these config keys, with the
    /// mean and spread of each metric
    #[arg(
        long,
        value_name = "KEY",
        value_delimiter = ',',
        conflicts_with = "across"
    )]
    pub group_by: Vec<String>,
    /// One row per group of runs that differ only in these config keys,
    /// such as seed
    #[arg(long, value_name = "KEY", value_delimiter = ',')]
    pub across: Vec<String>,
    /// Print JSON instead of a table
    #[arg(long)]
    pub json: bool,
}

#[derive(Args, Debug, Default)]
pub struct ShowArgs {
    /// Run to show [default: latest]
    pub run: Option<String>,
    /// Print JSON instead of text
    #[arg(long)]
    pub json: bool,
}

#[derive(Args, Debug, Default)]
pub struct PlotArgs {
    /// Runs to draw, one line each [default: latest, or every run when
    /// grouping or filtering]
    pub runs: Vec<String>,
    /// Draw every run of this project
    #[arg(short, long)]
    pub project: Option<String>,
    /// Draw every run with this tag (repeat to require several)
    #[arg(short, long)]
    pub tag: Vec<String>,
    /// One line per group of runs that share these config keys: their mean,
    /// with the range they span behind it
    #[arg(
        long,
        value_name = "KEY",
        value_delimiter = ',',
        conflicts_with = "across"
    )]
    pub group_by: Vec<String>,
    /// One line per group of runs that differ only in these config keys,
    /// such as seed
    #[arg(long, value_name = "KEY", value_delimiter = ',')]
    pub across: Vec<String>,
    /// Metrics to plot (names, words or globs) [default: all]
    #[arg(short, long, value_name = "PATTERN")]
    pub metrics: Vec<String>,
    /// Smoothing from 0 (none) to just under 1 (heavy)
    #[arg(short, long, default_value_t = 0.0, value_name = "WEIGHT")]
    pub smooth: f64,
    /// Logarithmic vertical axis
    #[arg(short, long)]
    pub log: bool,
    /// Horizontal axis: step, time, another metric, or a config key (one
    /// point per run). Write metric:NAME or config:KEY to say which is meant
    #[arg(short, long, default_value = "step", value_name = "WHAT")]
    pub x: String,
    /// Logarithmic horizontal axis
    #[arg(long)]
    pub log_x: bool,
    /// Show the chart from here on the horizontal axis
    #[arg(long, value_name = "X", allow_hyphen_values = true)]
    pub from: Option<f64>,
    /// Show the chart up to here on the horizontal axis
    #[arg(long, value_name = "X", allow_hyphen_values = true)]
    pub to: Option<f64>,
    /// Plot CPU, memory and GPU load instead of logged metrics
    #[arg(long)]
    pub system: bool,
    /// Chart height in lines
    #[arg(long, default_value_t = 14, value_name = "LINES")]
    pub height: u16,
    /// Chart width in columns [default: the terminal's width]
    #[arg(long, value_name = "COLUMNS")]
    pub width: Option<u16>,
    /// Draw at most this many charts
    #[arg(long, default_value_t = 12, value_name = "N")]
    pub max_charts: usize,
}

#[derive(Args, Debug, Default)]
pub struct CompareArgs {
    /// Runs to compare [default: the two newest]
    pub runs: Vec<String>,
    /// Metrics to include (names, words or globs) [default: all]
    #[arg(short, long, value_name = "PATTERN")]
    pub metrics: Vec<String>,
    /// Which value of each metric to compare
    #[arg(long, value_enum, default_value_t = Agg::Last)]
    pub agg: Agg,
    /// Show every config key, not only those that differ
    #[arg(short, long)]
    pub all: bool,
}

#[derive(Args, Debug, Default)]
pub struct HistoryArgs {
    /// Run to read [default: latest]
    pub run: Option<String>,
    /// Only these metrics (names, words or globs)
    #[arg(short, long, value_name = "PATTERN")]
    pub metrics: Vec<String>,
    /// Show the last N records
    #[arg(short = 'n', long, default_value_t = 20, value_name = "N")]
    pub lines: usize,
    /// Show every record
    #[arg(short, long)]
    pub all: bool,
    /// Keep printing as the run logs more, until it ends
    #[arg(short, long)]
    pub follow: bool,
    /// Print a CSV table: one row per step, one column per metric
    #[arg(long, conflicts_with_all = ["json", "follow"])]
    pub csv: bool,
    /// Print one JSON object per record
    #[arg(long)]
    pub json: bool,
    /// Read CPU, memory and GPU samples instead of logged metrics
    #[arg(long)]
    pub system: bool,
}

#[derive(Args, Debug, Default)]
pub struct EventsArgs {
    /// Run to read [default: latest]
    pub run: Option<String>,
    /// Show the last N events
    #[arg(short = 'n', long, default_value_t = 50, value_name = "N")]
    pub lines: usize,
    /// Show every event
    #[arg(short, long)]
    pub all: bool,
    /// Only events at least this severe: debug, info, warn, error
    #[arg(short, long, value_name = "LEVEL")]
    pub level: Option<String>,
    /// Keep printing as events arrive, until the run ends
    #[arg(short, long)]
    pub follow: bool,
    /// Print one JSON object per event
    #[arg(long)]
    pub json: bool,
}

#[derive(Args, Debug, Default)]
pub struct LogsArgs {
    /// Run to read [default: latest]
    pub run: Option<String>,
    /// Show the last N lines
    #[arg(short = 'n', long, default_value_t = 50, value_name = "N")]
    pub lines: usize,
    /// Show every line
    #[arg(short, long)]
    pub all: bool,
    /// Keep printing as the program prints, until the run ends
    #[arg(short, long)]
    pub follow: bool,
    /// Only what went to standard error
    #[arg(long, conflicts_with = "stdout")]
    pub stderr: bool,
    /// Only what went to standard output
    #[arg(long)]
    pub stdout: bool,
    /// Start each line with the time it was printed
    #[arg(short, long)]
    pub time: bool,
    /// Print one JSON object per line
    #[arg(long)]
    pub json: bool,
}

#[derive(Args, Debug)]
pub struct StopArgs {
    /// Runs to stop
    #[arg(required = true)]
    pub runs: Vec<String>,
    /// Why, for the record
    #[arg(short = 'm', long, value_name = "TEXT")]
    pub reason: Option<String>,
    /// Wait until the runs have ended
    #[arg(short, long)]
    pub wait: bool,
    /// With --wait: give up after this many seconds
    #[arg(long, default_value_t = 300, value_name = "SECONDS")]
    pub timeout: u64,
}

#[derive(Args, Debug, Default)]
pub struct ReproduceArgs {
    /// Run to reproduce [default: latest]
    pub run: Option<String>,
    /// Print only the uncommitted changes, as a patch for `git apply`
    #[arg(long, conflicts_with = "packages")]
    pub diff: bool,
    /// Print only the installed packages, for `pip install -r`
    #[arg(long)]
    pub packages: bool,
}

#[derive(Args, Debug, Default)]
pub struct WeightsArgs {
    /// Run to read [default: latest]
    pub run: Option<String>,
    /// Only tensors matching these names, words or globs
    #[arg(short, long, value_name = "PATTERN")]
    pub metrics: Vec<String>,
    /// Only this kind, such as weight or grad
    #[arg(short, long)]
    pub kind: Option<String>,
    /// Show the state at this step instead of the latest
    #[arg(long, value_name = "STEP")]
    pub step: Option<u64>,
    /// Show every recorded step of the selected tensors
    #[arg(long)]
    pub history: bool,
    /// Print one JSON object per row
    #[arg(long)]
    pub json: bool,
}

#[derive(Args, Debug, Default)]
pub struct ArtifactsArgs {
    /// Run to read [default: latest]
    pub run: Option<String>,
    /// Print one JSON object per version
    #[arg(long)]
    pub json: bool,
}

#[derive(Args, Debug)]
pub struct GetArgs {
    /// Artifact to fetch: NAME, NAME:v3, NAME:latest or NAME:ALIAS
    pub artifact: String,
    /// Run the artifact belongs to [default: latest]
    #[arg(short, long)]
    pub run: Option<String>,
    /// Where to put it: a directory, or a file name for a single-file artifact
    #[arg(short, long, value_name = "PATH", default_value = ".")]
    pub output: PathBuf,
    /// Replace files that already exist
    #[arg(short, long)]
    pub force: bool,
}

#[derive(Args, Debug, Default)]
pub struct UiArgs {
    #[command(flatten)]
    pub filter: RunFilter,
    /// How often to look for new data, in milliseconds
    #[arg(long, default_value_t = 1000, value_name = "MS")]
    pub interval: u64,
    /// With --remote: seconds between syncs
    #[arg(long, default_value_t = 5.0, value_name = "SECONDS")]
    pub sync_every: f64,
}

#[derive(Args, Debug, Default)]
pub struct SyncArgs {
    /// The store to copy, as host:path [default: --remote or $`OUNCE_REMOTE`]
    #[arg(value_name = "WHERE")]
    pub from: Option<String>,
    /// Also copy the contents of artifacts
    #[arg(long)]
    pub artifacts: bool,
    /// Keep syncing every so many seconds, until interrupted
    #[arg(short, long, value_name = "SECONDS", num_args = 0..=1, default_missing_value = "5")]
    pub watch: Option<f64>,
}

/// What of a run is private enough to stay behind unless it is asked for.
#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum Extra {
    /// The uncommitted changes and the list of installed packages
    Code,
    /// What the program printed
    Output,
    /// The command line the program was started with
    Command,
    /// All of them
    All,
}

#[derive(Args, Debug, Default)]
pub struct ShareArgs {
    /// Runs to share [default: every run, and those started while sharing]
    pub runs: Vec<String>,
    /// Share these too: code, output, command, or all (comma-separated or repeated).
    /// Without it, the metrics, settings, events and weight statistics are shared
    #[arg(long = "with", value_enum, value_delimiter = ',', value_name = "WHAT")]
    pub with: Vec<Extra>,
    /// Also share the contents of artifacts
    #[arg(long)]
    pub artifacts: bool,
    /// Let the other side ask the runs to stop
    #[arg(long)]
    pub allow_stop: bool,
    /// Speak on standard input and output instead of starting dumbpipe: for ssh, or any
    /// pipe of your own. Then the pipe is what has to keep others out
    #[arg(long)]
    pub stdio: bool,
}

#[derive(Args, Debug, Default)]
pub struct ExportArgs {
    /// Runs to export [default: every run that has ended]
    pub runs: Vec<String>,
    /// Include these too: code, output, command, or all (comma-separated or repeated).
    /// Without it, the metrics, settings, events and weight statistics are written
    #[arg(long = "with", value_enum, value_delimiter = ',', value_name = "WHAT")]
    pub with: Vec<Extra>,
    /// Also include the contents of artifacts
    #[arg(long)]
    pub artifacts: bool,
    /// Where to write the archive [default: standard output, when it is not a terminal]
    #[arg(short, long, value_name = "FILE")]
    pub output: Option<PathBuf>,
}

#[derive(Args, Debug, Default)]
pub struct ImportArgs {
    /// The archive to read, or - for standard input. Leave it out with --remote, to
    /// import from the store over there
    pub archive: Option<PathBuf>,
    /// Import only these runs (repeat for several) [default: every run that has ended]
    #[arg(short, long = "run", value_name = "RUN")]
    pub runs: Vec<String>,
    /// Give the run this id here, when a different run already has its own
    #[arg(long = "as", value_name = "ID")]
    pub rename: Option<String>,
    /// With --remote: bring the contents of artifacts too
    #[arg(long)]
    pub artifacts: bool,
}

#[derive(Args, Debug)]
pub struct TagArgs {
    pub run: String,
    /// Tags to add (or to remove with --remove)
    #[arg(required = true)]
    pub tags: Vec<String>,
    /// Remove the tags instead of adding them
    #[arg(short, long)]
    pub remove: bool,
}

#[derive(Args, Debug)]
pub struct NoteArgs {
    pub run: String,
    /// The new notes; an empty string clears them
    pub text: String,
}

#[derive(Args, Debug)]
pub struct RenameArgs {
    pub run: String,
    pub name: String,
}

#[derive(Args, Debug)]
pub struct RmArgs {
    /// Runs to delete
    #[arg(required = true)]
    pub runs: Vec<String>,
    /// Do not ask for confirmation
    #[arg(short, long)]
    pub yes: bool,
    /// Also delete runs that are still running
    #[arg(short, long)]
    pub force: bool,
}

#[derive(Args, Debug)]
pub struct GcArgs {
    /// Leave objects younger than this many seconds alone
    #[arg(long, default_value_t = 60, value_name = "SECONDS")]
    pub grace: u64,
}

#[derive(Args, Debug, Default)]
pub struct PathArgs {
    /// Print this run's directory instead of the store's
    pub run: Option<String>,
}

#[derive(Args, Debug)]
pub struct CompletionsArgs {
    #[arg(value_enum)]
    pub shell: clap_complete::Shell,
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;

    #[test]
    fn the_command_definition_is_consistent() {
        Cli::command().debug_assert();
    }

    #[test]
    fn typical_invocations_parse() {
        for args in [
            vec!["ounce", "ls"],
            vec![
                "ounce", "list", "-p", "mnist", "-s", "running", "-n", "5", "--sort", "loss", "-r",
            ],
            vec!["ounce", "show"],
            vec!["ounce", "show", "latest", "--json"],
            vec![
                "ounce", "plot", "@0", "@1", "-m", "loss", "-m", "val/*", "--smooth", "0.9",
                "--log", "-x", "time",
            ],
            vec!["ounce", "compare", "a", "b", "--agg", "min"],
            vec!["ounce", "tail", "-f", "-m", "loss"],
            vec!["ounce", "history", "--csv", "--all"],
            vec!["ounce", "events", "--level", "warn"],
            vec!["ounce", "weights", "--history", "-m", "fc1.weight"],
            vec!["ounce", "artifacts"],
            vec![
                "ounce",
                "get",
                "model:best",
                "-r",
                "latest",
                "-o",
                "out",
                "--force",
            ],
            vec!["ounce", "watch"],
            vec!["ounce", "ui", "--interval", "250"],
            vec!["ounce", "tag", "latest", "a", "b"],
            vec!["ounce", "tag", "latest", "a", "--remove"],
            vec!["ounce", "note", "latest", "some text"],
            vec!["ounce", "rename", "latest", "new-name"],
            vec!["ounce", "rm", "a", "b", "-y"],
            vec!["ounce", "gc", "--grace", "0"],
            vec!["ounce", "path"],
            vec!["ounce", "--dir", "/tmp/x", "--color", "never", "ls"],
            vec!["ounce", "ls", "--dir", "/tmp/x"],
            vec!["ounce", "completions", "zsh"],
            vec!["ounce", "--remote", "gpu:proj", "ls"],
            vec![
                "ounce",
                "ui",
                "--remote",
                "me@gpu:~/proj",
                "--sync-every",
                "2",
            ],
            vec!["ounce", "sync", "gpu:proj", "--artifacts"],
            vec!["ounce", "sync", "--remote", "gpu:proj", "--watch"],
            vec!["ounce", "sync", "gpu:proj", "-w", "30"],
            vec!["ounce", "share"],
            vec![
                "ounce",
                "share",
                "baseline",
                "sgd",
                "--with",
                "code,output",
                "--with",
                "command",
                "--artifacts",
                "--allow-stop",
            ],
            vec!["ounce", "share", "--stdio", "--with", "all"],
            vec!["ounce", "--remote", "peer:abcdef", "ui"],
            vec!["ounce", "export", "-o", "runs.tar"],
            vec![
                "ounce",
                "export",
                "baseline",
                "--with",
                "all",
                "--artifacts",
            ],
            vec!["ounce", "import", "runs.tar"],
            vec!["ounce", "import", "-", "-r", "baseline", "--as", "job-18"],
            vec![
                "ounce",
                "--remote",
                "peer:abcdef",
                "import",
                "-r",
                "a",
                "-r",
                "b",
                "--artifacts",
            ],
            vec![
                "ounce",
                "ls",
                "--group-by",
                "lr,optimizer",
                "--sort",
                "val/loss",
            ],
            vec![
                "ounce",
                "plot",
                "-m",
                "val/acc",
                "-x",
                "config:lr",
                "--log-x",
            ],
            vec!["ounce", "plot", "-x", "epoch", "--from", "2", "--to", "10"],
            vec!["ounce", "plot", "--from", "-5"],
            vec!["ounce", "ls", "--across", "seed", "--json"],
            vec![
                "ounce", "plot", "--across", "seed", "-m", "loss", "-p", "mnist", "-t", "sweep",
            ],
            vec!["ounce", "plot", "a", "b", "c", "--group-by", "lr"],
            vec!["ounce", "logs"],
            vec!["ounce", "output", "latest", "-f", "--stderr", "-t"],
            vec!["ounce", "logs", "-n", "5", "--json"],
            vec![
                "ounce",
                "stop",
                "a",
                "b",
                "-m",
                "flat",
                "--wait",
                "--timeout",
                "10",
            ],
            vec!["ounce", "reproduce"],
            vec!["ounce", "reproduce", "latest", "--diff"],
            vec!["ounce", "--style", "ascii", "plot"],
            vec!["ounce", "plot", "--style", "braille"],
            vec!["ounce", "ui", "--style", "line"],
        ] {
            Cli::try_parse_from(&args).unwrap_or_else(|e| panic!("{args:?}: {e}"));
        }
    }

    #[test]
    fn mistakes_are_rejected() {
        for args in [
            vec!["ounce"],
            vec!["ounce", "frobnicate"],
            vec!["ounce", "tag", "latest"],
            vec!["ounce", "rm"],
            vec!["ounce", "history", "--csv", "--follow"],
            vec!["ounce", "ls", "--agg", "median"],
            vec!["ounce", "plot", "--smooth", "lots"],
            vec!["ounce", "plot", "--style", "crayon"],
            vec!["ounce", "stop"],
            vec!["ounce", "ls", "--group-by", "lr", "--across", "seed"],
            vec!["ounce", "--remote", "gpu:proj", "--dir", "/tmp/x", "ls"],
            vec!["ounce", "logs", "--stderr", "--stdout"],
            vec!["ounce", "reproduce", "--diff", "--packages"],
            vec!["ounce", "share", "--with", "everything"],
            vec!["ounce", "export", "--with"],
        ] {
            assert!(
                Cli::try_parse_from(&args).is_err(),
                "{args:?} should not parse"
            );
        }
    }
}
