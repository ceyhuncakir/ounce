//! The commands that print and exit.

pub mod artifacts;
pub mod edit;
pub mod list;
pub mod plot;
pub mod reproduce;
pub mod show;
pub mod stream;
pub mod sync;
pub mod weights;

use anyhow::{Result, bail};
use ounce::{MetricSummary, RunInfo, Status, Store};

use crate::Ctx;
use crate::cli::{Agg, RunFilter};
use crate::style::Paint;

impl Ctx<'_> {
    /// The store this command works on.
    pub(crate) fn store(&self) -> Result<Store> {
        Ok(Store::find(self.dir.as_deref())?)
    }

    /// The store, for a command that changes it. A copy of a store from
    /// another machine is not to be changed: the next sync would undo it.
    pub(crate) fn own_store(&self, action: &str) -> Result<Store> {
        let store = self.store()?;
        if let Some(mirror) = store.mirror() {
            bail!(
                "this is a copy of {}; {action} there, on the machine that has the runs",
                mirror.source
            );
        }
        Ok(store)
    }

    /// The run a command should act on: the reference given, or the newest.
    pub(crate) fn run_or_latest(&self, reference: Option<&str>) -> Result<RunInfo> {
        let store = self.store()?;
        match reference {
            Some(reference) => Ok(store.resolve(reference)?),
            None => {
                let mut runs = store.runs()?;
                if runs.is_empty() {
                    bail!("no runs yet in {}", store.root().display());
                }
                Ok(runs.swap_remove(0))
            }
        }
    }
}

/// Keep the runs that pass every given filter.
pub(crate) fn filter_runs(
    runs: Vec<RunInfo>,
    filter: &RunFilter,
    now: f64,
) -> Result<Vec<RunInfo>> {
    let status: Option<Status> = match &filter.status {
        Some(text) => Some(text.parse().map_err(anyhow::Error::msg)?),
        None => None,
    };
    Ok(runs
        .into_iter()
        .filter(|run| {
            filter
                .project
                .as_ref()
                .is_none_or(|project| &run.meta.project == project)
                && status.is_none_or(|status| run.status_at(now) == status)
                && filter.tag.iter().all(|tag| run.meta.tags.contains(tag))
        })
        .collect())
}

pub(crate) fn status_paint(status: Status) -> Paint {
    match status {
        Status::Running => Paint::GREEN,
        Status::Finished => Paint::PLAIN,
        Status::Failed | Status::Crashed => Paint::RED,
        Status::Interrupted | Status::Stopped => Paint::YELLOW,
    }
}

/// The value of a metric digest that `agg` asks for.
pub(crate) fn aggregate(metric: &MetricSummary, agg: Agg) -> Option<f64> {
    match agg {
        Agg::Last => (metric.total() > 0).then_some(metric.last.0),
        Agg::Min => metric.min(),
        Agg::Max => metric.max(),
        Agg::Mean => metric.mean(),
    }
}

/// Every metric name that appears in any of the runs, sorted.
pub(crate) fn metric_names(runs: &[RunInfo]) -> Vec<&str> {
    let mut names: Vec<&str> = runs
        .iter()
        .flat_map(|run| run.summary.metrics.keys().map(String::as_str))
        .collect();
    names.sort_unstable();
    names.dedup();
    names
}
