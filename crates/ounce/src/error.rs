use std::fmt;
use std::io;
use std::path::{Path, PathBuf};

/// Everything that can go wrong when reading or writing a store.
#[derive(Debug)]
pub enum Error {
    /// A filesystem operation failed.
    Io { path: PathBuf, source: io::Error },
    /// A file exists but does not hold what was expected.
    Json {
        path: PathBuf,
        source: serde_json::Error,
    },
    /// No store was found from the given directory upwards.
    NoStore { searched: PathBuf },
    /// A run reference matched nothing.
    RunNotFound(String),
    /// A run reference matched more than one run.
    AmbiguousRun {
        reference: String,
        candidates: Vec<String>,
    },
    /// An argument or a state that the caller can fix.
    Invalid(String),
    /// The background writer hit an error earlier; data after it was dropped.
    Background(String),
}

pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    pub(crate) fn io(path: impl AsRef<Path>, source: io::Error) -> Self {
        Error::Io {
            path: path.as_ref().to_path_buf(),
            source,
        }
    }

    pub(crate) fn json(path: impl AsRef<Path>, source: serde_json::Error) -> Self {
        Error::Json {
            path: path.as_ref().to_path_buf(),
            source,
        }
    }

    pub(crate) fn invalid(msg: impl Into<String>) -> Self {
        Error::Invalid(msg.into())
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io { path, source } => write!(f, "{}: {source}", path.display()),
            Error::Json { path, source } => {
                write!(f, "{}: not valid ounce data ({source})", path.display())
            }
            Error::NoStore { searched } => write!(
                f,
                "no ounce store found in {} or any parent directory (runs create one on first use, \
                 or point OUNCE_DIR / --dir at an existing store)",
                searched.display()
            ),
            Error::RunNotFound(reference) => write!(f, "no run matches '{reference}'"),
            Error::AmbiguousRun {
                reference,
                candidates,
            } => write!(
                f,
                "'{reference}' matches {} runs: {}",
                candidates.len(),
                candidates.join(", ")
            ),
            Error::Invalid(msg) => f.write_str(msg),
            Error::Background(msg) => write!(f, "background writer failed: {msg}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io { source, .. } => Some(source),
            Error::Json { source, .. } => Some(source),
            _ => None,
        }
    }
}
