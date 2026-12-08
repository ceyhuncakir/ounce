use std::fs;
use std::hash::{BuildHasher, Hasher};
use std::io;
use std::path::Path;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicI64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

/// Seconds since the Unix epoch, with sub-millisecond resolution.
pub fn now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64())
}

/// A random 64-bit value without pulling in a random number crate: the
/// standard library seeds `RandomState` from the operating system.
pub(crate) fn random_u64() -> u64 {
    let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    hasher.write_u128(nanos);
    hasher.write_u32(std::process::id());
    hasher.finish()
}

/// One of `items`, chosen by `x`. The slice must not be empty.
pub(crate) fn pick_by<T: Copy>(items: &[T], x: u64) -> T {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the remainder is below the length, which is a usize"
    )]
    let index = (x % items.len() as u64) as usize;
    items[index]
}

/// The step of the latest log call, shared by the run's handle, its writer
/// and the system sampler. There is none before the first call.
#[derive(Debug)]
pub(crate) struct StepCounter(AtomicI64);

impl StepCounter {
    const NONE: i64 = -1;

    pub(crate) fn new(last: Option<u64>) -> Self {
        Self(AtomicI64::new(last.map_or(Self::NONE, Self::stored)))
    }

    /// The step of the latest log call, if there was one.
    pub(crate) fn last(&self) -> Option<u64> {
        u64::try_from(self.0.load(Ordering::Relaxed)).ok()
    }

    /// Record a log call at a step the caller chose.
    pub(crate) fn set(&self, step: u64) {
        self.0.store(Self::stored(step), Ordering::Relaxed);
    }

    /// Move on to the next step, and say which it is. The first is 0.
    pub(crate) fn advance(&self) -> u64 {
        u64::try_from(self.0.fetch_add(1, Ordering::Relaxed) + 1).unwrap_or(0)
    }

    /// A step beyond what the counter can hold is kept as the largest it can.
    fn stored(step: u64) -> i64 {
        i64::try_from(step).unwrap_or(i64::MAX)
    }
}

/// A short lowercase identifier such as `k3x9a2b1`. The first character is
/// always a letter so an id never reads as a number.
pub(crate) fn random_id(len: usize) -> String {
    const LETTERS: &[u8] = b"abcdefghijklmnopqrstuvwxyz";
    const ALNUM: &[u8] = b"abcdefghijklmnopqrstuvwxyz0123456789";
    let mut x = random_u64();
    let mut id = String::with_capacity(len);
    for i in 0..len {
        let alphabet = if i == 0 { LETTERS } else { ALNUM };
        id.push(char::from(pick_by(alphabet, x)));
        x /= alphabet.len() as u64;
        if x == 0 {
            x = random_u64();
        }
    }
    id
}

/// Replace `path` with `bytes` so that a reader sees either the old file or
/// the new one, never a half-written file.
pub(crate) fn write_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("file");
    let tmp = path.with_file_name(format!(".{name}.{}.tmp", std::process::id()));
    fs::write(&tmp, bytes)?;
    match fs::rename(&tmp, path) {
        Ok(()) => Ok(()),
        Err(e) => {
            let _ = fs::remove_file(&tmp);
            Err(e)
        }
    }
}

/// This machine's host name, or an empty string when it cannot be read.
pub fn hostname() -> &'static str {
    static HOST: OnceLock<String> = OnceLock::new();
    HOST.get_or_init(read_hostname)
}

#[cfg(unix)]
fn read_hostname() -> String {
    let mut buf = [0u8; 256];
    // SAFETY: `buf` is a valid writable buffer of the length passed.
    let rc = unsafe { libc::gethostname(buf.as_mut_ptr().cast(), buf.len()) };
    if rc != 0 {
        return String::new();
    }
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

#[cfg(not(unix))]
fn read_hostname() -> String {
    std::env::var("COMPUTERNAME").unwrap_or_default()
}

/// Whether a process with this id exists on this machine.
#[cfg(unix)]
pub fn pid_alive(pid: u32) -> bool {
    if pid == 0 || pid > i32::MAX as u32 {
        return false;
    }
    // SAFETY: signal 0 performs the permission and existence checks only.
    let rc = unsafe { libc::kill(pid as libc::pid_t, 0) };
    rc == 0 || io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
}

#[cfg(not(unix))]
pub fn pid_alive(_pid: u32) -> bool {
    // Without a cheap check, liveness falls back to the heartbeat alone.
    true
}

/// Whether `s` can be a run id or an artifact name: letters, digits, `.`,
/// `_` and `-`, at most 64 of them, not starting with `.` or `-`.
///
/// They end up in file names, command lines and tables, so anything that
/// takes one from outside (another machine, an archive) checks it with this
/// before making a path of it.
pub fn valid_ident(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 64
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b'.')
        && !s.starts_with('.')
        && !s.starts_with('-')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_are_well_formed_and_distinct() {
        let ids: Vec<String> = (0..200).map(|_| random_id(8)).collect();
        for id in &ids {
            assert_eq!(id.len(), 8);
            assert!(id.as_bytes()[0].is_ascii_lowercase());
            assert!(
                id.bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
            );
        }
        let unique: std::collections::HashSet<_> = ids.iter().collect();
        assert_eq!(unique.len(), ids.len());
    }

    #[test]
    fn atomic_write_replaces_and_leaves_no_temp_file() {
        let dir = std::env::temp_dir().join(format!("ounce-util-{}", random_id(8)));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("meta.json");
        write_atomic(&path, b"one").unwrap();
        write_atomic(&path, b"two").unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"two");
        let names: Vec<_> = fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(names.len(), 1, "{names:?}");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn own_pid_is_alive_and_zero_is_not() {
        assert!(pid_alive(std::process::id()));
        assert!(!pid_alive(0));
    }

    #[test]
    fn identifiers() {
        assert!(valid_ident("model"));
        assert!(valid_ident("resnet-50_v1.2"));
        assert!(!valid_ident(""));
        assert!(!valid_ident("../etc"));
        assert!(!valid_ident("a b"));
        assert!(!valid_ident("-rf"));
        assert!(!valid_ident(&"x".repeat(65)));
    }
}
