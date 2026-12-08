//! Lightweight local experiment tracking for machine learning.
//!
//! A run records scalar metrics, events, weight statistics, artifacts and
//! system load into plain files under a `.ounce` directory. There is no
//! server, no account and no daemon: the `ounce` command line reads the same
//! files to list, compare and plot runs in the terminal.
//!
//! # Writing
//!
//! ```no_run
//! use ounce::Level;
//!
//! let run = ounce::init("mnist")
//!     .config(serde_json::json!({"lr": 1e-3, "epochs": 3}))
//!     .start()?;
//!
//! for step in 0..300u64 {
//!     let loss = (-(step as f64) / 100.0).exp();
//!     run.log([("train/loss", loss)]);
//!     if step % 100 == 99 {
//!         run.event(Level::Info, format!("epoch {} done", step / 100));
//!     }
//! }
//! run.finish()?;
//! # Ok::<(), ounce::Error>(())
//! ```
//!
//! # Reading
//!
//! ```no_run
//! let store = ounce::Store::find(None)?;
//! for run in store.runs()? {
//!     println!("{} {} {:?}", run.id(), run.status(), run.last_step());
//! }
//! let latest = store.resolve("latest")?;
//! let scalars = latest.scalars()?;
//! if let Some(loss) = scalars.get("train/loss") {
//!     println!("{} points, last {:?}", loss.len(), loss.last());
//! }
//! # Ok::<(), ounce::Error>(())
//! ```

#![warn(missing_docs)]

mod artifact;
mod error;
mod meta;
mod names;
mod record;
mod run;
mod store;
mod summary;
mod system;
mod tensor;
mod util;

pub use artifact::{ArtifactOptions, hash_file, restore, select};
pub use error::{Error, Result};
pub use meta::{FORMAT_VERSION, GitInfo, RunMeta, Status, StopRequest, flatten, update_meta};
pub use record::{
    ArtifactFile, ArtifactRecord, Chunk, EventRecord, Histogram, Level, Num, OutputRecord, Scalars,
    Series, Tail, TensorRecord, for_each_scalar_line, parse_jsonl, read_jsonl,
};
pub use run::{Init, Run, init};
pub use store::{ENV_DIR, GcReport, Mirror, RunInfo, STALE_AFTER_SECS, STORE_DIR, Store, pick};
pub use summary::{Mark, MetricSummary, Pace, Summary};
pub use tensor::{DEFAULT_BINS, Dtype, TensorStats};
pub use util::{hostname, now, pid_alive, valid_ident};
