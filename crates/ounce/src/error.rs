use std::fmt;
use std::io;
use std::path::{Path, PathBuf};

/// Everything that can go wrong when reading or writing a store.
#[derive(Debug)]
pub enum Error {
    /// A filesystem operation failed.
    Io {
        /// The file or directory involved.
        path: PathBuf,
        /// What the operating system said.
        source: io::Error,
    },
    /// A file exists but does not hold what was expected.
    Json {
        /// The file that could not be understood.
        path: PathBuf,
        /// Where parsing stopped, and why.
        source: serde_json::Error,
    },
    /// No store was found from the given directory upwards.
    NoStore {
        /// The directory the search started from.
        searched: PathBuf,
    },
    /// A run reference matched nothing.
    RunNotFound(String),
    /// A run reference matched more than one run.
    AmbiguousRun {
        /// The reference as it was given.
        reference: String,
        /// The runs it could mean.
        candidates: Vec<String>,
    },
    /// An argument or a state that the caller can fix.
    Invalid(String),
    /// The background writer hit an error earlier; data after it was dropped.
    Background(String),
}

/// A result whose error is an ounce [`Error`].
pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    pub(crate) fn io(path: impl AsRef<Path>, source: io::Error) -> Self {
        Self::Io {
            path: path.as_ref().to_path_buf(),
            source,
        }
    }

    pub(crate) fn json(path: impl AsRef<Path>, source: serde_json::Error) -> Self {
        Self::Json {
            path: path.as_ref().to_path_buf(),
            source,
        }
    }

    pub(crate) fn invalid(msg: impl Into<String>) -> Self {
        Self::Invalid(msg.into())
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, source } => write!(f, "{}: {source}", path.display()),
            Self::Json { path, source } => {
                write!(f, "{}: not valid ounce data ({source})", path.display())
            }
            Self::NoStore { searched } => write!(
                f,
                "no ounce store found in {} or any parent directory (runs create one on first use, \
                 or point OUNCE_DIR / --dir at an existing store)",
                searched.display()
            ),
            Self::RunNotFound(reference) => write!(f, "no run matches '{reference}'"),
            Self::AmbiguousRun {
                reference,
                candidates,
            } => write!(
                f,
                "'{reference}' matches {} runs: {}",
                candidates.len(),
                candidates.join(", ")
            ),
            Self::Invalid(msg) => f.write_str(msg),
            Self::Background(msg) => write!(f, "background writer failed: {msg}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            Self::Json { source, .. } => Some(source),
            _ => None,
        }
    }
}
