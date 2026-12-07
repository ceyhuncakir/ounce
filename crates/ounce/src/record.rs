//! The records a run is made of, and the line formats they are stored in.
//!
//! Every data file is JSON Lines: one self-contained JSON object per line,
//! appended and never rewritten. A reader only trusts complete lines, so a
//! process that dies mid-write costs at most the line it was writing.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fmt;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::str::FromStr;

use serde::de::{self, DeserializeOwned, IgnoredAny, MapAccess, Visitor};
use serde::ser::SerializeMap;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::Value;

/// A float that survives JSON: `NaN` and the infinities, which JSON cannot
/// express as numbers, are written as the strings `"NaN"`, `"Infinity"` and
/// `"-Infinity"`. A diverged loss is exactly the value that must not be lost.
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct Num(pub f64);

impl From<f64> for Num {
    fn from(v: f64) -> Self {
        Self(v)
    }
}

impl From<Num> for f64 {
    fn from(v: Num) -> Self {
        v.0
    }
}

impl Serialize for Num {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let v = self.0;
        if v.is_finite() {
            s.serialize_f64(v)
        } else if v.is_nan() {
            s.serialize_str("NaN")
        } else if v > 0.0 {
            s.serialize_str("Infinity")
        } else {
            s.serialize_str("-Infinity")
        }
    }
}

impl<'de> Deserialize<'de> for Num {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct NumVisitor;
        impl Visitor<'_> for NumVisitor {
            type Value = Num;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a number, or one of \"NaN\", \"Infinity\", \"-Infinity\"")
            }
            fn visit_f64<E>(self, v: f64) -> Result<Num, E> {
                Ok(Num(v))
            }
            fn visit_i64<E>(self, v: i64) -> Result<Num, E> {
                Ok(Num(v as f64))
            }
            fn visit_u64<E>(self, v: u64) -> Result<Num, E> {
                Ok(Num(v as f64))
            }
            fn visit_unit<E>(self) -> Result<Num, E> {
                Ok(Num(f64::NAN))
            }
            fn visit_str<E: de::Error>(self, v: &str) -> Result<Num, E> {
                match v {
                    "NaN" | "nan" => Ok(Num(f64::NAN)),
                    "Infinity" | "inf" | "+Infinity" => Ok(Num(f64::INFINITY)),
                    "-Infinity" | "-inf" => Ok(Num(f64::NEG_INFINITY)),
                    other => Err(E::invalid_value(de::Unexpected::Str(other), &self)),
                }
            }
        }
        d.deserialize_any(NumVisitor)
    }
}

/// How loud an event is.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[serde(rename_all = "lowercase")]
pub enum Level {
    /// Detail for whoever is debugging.
    Debug,
    /// Something worth knowing.
    Info,
    /// Something that may need attention.
    Warn,
    /// Something went wrong.
    Error,
}

impl Level {
    /// The level as it is written in `events.jsonl`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Debug => "debug",
            Self::Info => "info",
            Self::Warn => "warn",
            Self::Error => "error",
        }
    }
}

impl fmt::Display for Level {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Level {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "debug" => Ok(Self::Debug),
            "info" => Ok(Self::Info),
            "warn" | "warning" => Ok(Self::Warn),
            "error" | "err" => Ok(Self::Error),
            other => Err(format!(
                "unknown level '{other}' (expected debug, info, warn or error)"
            )),
        }
    }
}

/// Something that happened at a point in time: an epoch ended, a checkpoint
/// was written, the learning rate dropped.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct EventRecord {
    /// Unix time in seconds.
    pub t: f64,
    /// The step the run was at.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub s: Option<u64>,
    /// How loud it is.
    pub level: Level,
    /// What happened.
    pub msg: String,
    /// Free-form structured fields.
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub data: Value,
}

/// One line the program printed.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct OutputRecord {
    /// Unix time in seconds at which the line was completed.
    pub t: f64,
    /// Written to standard error rather than standard output.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub err: bool,
    /// The line, without its newline.
    pub text: String,
}

/// Puts printed text back together into lines.
///
/// Programs print in pieces, and progress bars redraw one line over and over
/// with carriage returns. A line is handed on when its newline arrives, and
/// holds what was on screen at that moment: of a progress bar, only its final
/// state.
#[derive(Debug, Default)]
pub(crate) struct LineBuffer {
    /// Text since the last newline or carriage return.
    current: String,
    /// What a carriage return left on screen, in case nothing overwrites it.
    shadow: String,
}

impl LineBuffer {
    /// A line longer than this is broken, so that a program that never
    /// prints a newline cannot grow the buffer without bound.
    const MAX_LINE: usize = 16 * 1024;

    pub(crate) fn push(&mut self, text: &str, mut emit: impl FnMut(String)) {
        for piece in text.split_inclusive(['\n', '\r']) {
            let (body, end) = match piece.as_bytes().last() {
                Some(b'\n') => (&piece[..piece.len() - 1], Some('\n')),
                Some(b'\r') => (&piece[..piece.len() - 1], Some('\r')),
                _ => (piece, None),
            };
            self.current.push_str(body);
            match end {
                Some('\n') => emit(self.take()),
                // A return: what is on the line stays on screen until
                // something is written over it.
                Some(_) if !self.current.is_empty() => {
                    self.shadow = std::mem::take(&mut self.current);
                }
                _ => {}
            }
            if self.current.len() > Self::MAX_LINE {
                emit(self.take());
            }
        }
    }

    /// Whatever is waiting for a newline that never came.
    pub(crate) fn finish(&mut self) -> Option<String> {
        (!self.current.is_empty() || !self.shadow.is_empty()).then(|| self.take())
    }

    fn take(&mut self) -> String {
        let shadow = std::mem::take(&mut self.shadow);
        if self.current.is_empty() {
            shadow
        } else {
            std::mem::take(&mut self.current)
        }
    }
}

/// A fixed-width histogram over `[lo, hi]`.
#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq)]
pub struct Histogram {
    /// The lower edge of the first bin.
    pub lo: Num,
    /// The upper edge of the last bin.
    pub hi: Num,
    /// How many values fell into each bin, lowest bin first.
    pub counts: Vec<u64>,
}

/// Statistics of one tensor (a weight, a gradient, an activation) at one step.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct TensorRecord {
    /// Unix time in seconds.
    pub t: f64,
    /// The step the run was at.
    pub s: u64,
    /// Which tensor, such as `fc1.weight`.
    pub name: String,
    /// `weight`, `grad`, or whatever the caller chose.
    pub kind: String,
    /// The tensor's dimensions, when known.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shape: Vec<u64>,
    /// The statistics themselves.
    #[serde(flatten)]
    pub stats: crate::tensor::TensorStats,
}

/// One file inside an artifact.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct ArtifactFile {
    /// Path relative to the artifact root, with `/` separators.
    pub path: String,
    /// SHA-256 of the contents, as lowercase hex.
    pub sha256: String,
    /// Size in bytes.
    pub size: u64,
}

/// A versioned file or directory attached to a run: a checkpoint, a dataset
/// snapshot, a plot.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct ArtifactRecord {
    /// Unix time in seconds.
    pub t: f64,
    /// The step this version belongs to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub s: Option<u64>,
    /// The artifact's name.
    pub name: String,
    /// Counts from 0 for each name within a run.
    pub version: u32,
    /// Free-form category such as `model` or `dataset`.
    pub kind: String,
    /// Where the files came from.
    pub source: String,
    /// True for a directory artifact, false for a single file.
    #[serde(default)]
    pub is_dir: bool,
    /// Hash over the file list; equal digests mean equal contents.
    pub digest: String,
    /// Total size in bytes.
    pub size: u64,
    /// Whether the bytes were copied into the store.
    pub stored: bool,
    /// Every file of the artifact.
    pub files: Vec<ArtifactFile>,
    /// Extra names for this version, such as `best`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub aliases: Vec<String>,
    /// Whatever the caller attached.
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub metadata: Value,
}

// ---------------------------------------------------------------------------
// Scalar lines: {"s":12,"t":1765038000.123,"m":{"train/loss":0.31}}
// ---------------------------------------------------------------------------

struct ScalarLineOut<'a> {
    step: u64,
    t: f64,
    values: &'a [(String, f64)],
}

struct ValuesOut<'a>(&'a [(String, f64)]);

impl Serialize for ValuesOut<'_> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let mut map = s.serialize_map(Some(self.0.len()))?;
        for (k, v) in self.0 {
            map.serialize_entry(k, &Num(*v))?;
        }
        map.end()
    }
}

impl Serialize for ScalarLineOut<'_> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let mut map = s.serialize_map(Some(3))?;
        map.serialize_entry("s", &self.step)?;
        // Milliseconds are plenty and keep the lines short.
        map.serialize_entry("t", &((self.t * 1000.0).round() / 1000.0))?;
        map.serialize_entry("m", &ValuesOut(self.values))?;
        map.end()
    }
}

/// Append one scalar line (with its trailing newline) to `buf`.
pub(crate) fn write_scalar_line(buf: &mut Vec<u8>, step: u64, t: f64, values: &[(String, f64)]) {
    // Serialising plain numbers and strings into a Vec cannot fail.
    let _ = serde_json::to_writer(&mut *buf, &ScalarLineOut { step, t, values });
    buf.push(b'\n');
}

/// A string borrowed from the input when it holds no escapes.
struct Key<'a>(Cow<'a, str>);

impl<'de> Deserialize<'de> for Key<'de> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct KeyVisitor;
        impl<'de> Visitor<'de> for KeyVisitor {
            type Value = Key<'de>;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a string")
            }
            fn visit_borrowed_str<E>(self, v: &'de str) -> Result<Key<'de>, E> {
                Ok(Key(Cow::Borrowed(v)))
            }
            fn visit_str<E>(self, v: &str) -> Result<Key<'de>, E> {
                Ok(Key(Cow::Owned(v.to_owned())))
            }
            fn visit_string<E>(self, v: String) -> Result<Key<'de>, E> {
                Ok(Key(Cow::Owned(v)))
            }
        }
        d.deserialize_str(KeyVisitor)
    }
}

struct ValuesIn<'a>(Vec<(Cow<'a, str>, f64)>);

impl<'de> Deserialize<'de> for ValuesIn<'de> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = ValuesIn<'de>;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("an object of metric values")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut out = Vec::with_capacity(map.size_hint().unwrap_or(4));
                while let Some(Key(k)) = map.next_key()? {
                    let Num(v) = map.next_value()?;
                    out.push((k, v));
                }
                Ok(ValuesIn(out))
            }
        }
        d.deserialize_map(V)
    }
}

struct ScalarLineIn<'a> {
    step: u64,
    t: f64,
    values: Vec<(Cow<'a, str>, f64)>,
}

impl<'de> Deserialize<'de> for ScalarLineIn<'de> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = ScalarLineIn<'de>;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a scalar record")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let (mut step, mut t, mut values) = (None, None, None);
                while let Some(Key(k)) = map.next_key()? {
                    match k.as_ref() {
                        "s" => step = Some(map.next_value::<u64>()?),
                        "t" => t = Some(map.next_value::<f64>()?),
                        "m" => values = Some(map.next_value::<ValuesIn<'_>>()?.0),
                        _ => {
                            map.next_value::<IgnoredAny>()?;
                        }
                    }
                }
                Ok(ScalarLineIn {
                    step: step.ok_or_else(|| de::Error::missing_field("s"))?,
                    t: t.unwrap_or(0.0),
                    values: values.ok_or_else(|| de::Error::missing_field("m"))?,
                })
            }
        }
        d.deserialize_map(V)
    }
}

/// Call `f(step, time, values)` for every complete, valid scalar line in
/// `bytes`. Returns how many non-empty lines were skipped as unreadable.
pub fn for_each_scalar_line(
    bytes: &[u8],
    mut f: impl FnMut(u64, f64, &[(Cow<'_, str>, f64)]),
) -> u64 {
    let mut skipped = 0;
    for line in bytes.split(|&b| b == b'\n') {
        if line.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        match serde_json::from_slice::<ScalarLineIn<'_>>(line) {
            Ok(rec) => f(rec.step, rec.t, &rec.values),
            Err(_) => skipped += 1,
        }
    }
    skipped
}

/// One metric over time. The three vectors always have the same length.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Series {
    /// The step of each point.
    pub steps: Vec<u64>,
    /// When each point was logged (Unix seconds).
    pub times: Vec<f64>,
    /// The values. NaN and infinity appear as such.
    pub values: Vec<f64>,
}

impl Series {
    /// Number of points.
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Whether there are no points.
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// The most recent value.
    pub fn last(&self) -> Option<f64> {
        self.values.last().copied()
    }

    fn push(&mut self, step: u64, t: f64, v: f64) {
        self.steps.push(step);
        self.times.push(t);
        self.values.push(v);
    }
}

/// Every scalar metric of a run, keyed by name.
#[derive(Clone, Debug, Default)]
pub struct Scalars {
    /// The metrics by name, in name order.
    pub series: BTreeMap<String, Series>,
    /// Number of log records read.
    pub records: u64,
    /// Lines that could not be parsed.
    pub skipped: u64,
    /// Time of the first record.
    pub first_time: Option<f64>,
    /// Time of the latest record.
    pub last_time: Option<f64>,
    /// Step of the latest record.
    pub last_step: Option<u64>,
}

impl Scalars {
    /// Read a whole `metrics.jsonl` (or `system.jsonl`). A missing file is an
    /// empty set, not an error: the run simply has not logged anything yet.
    ///
    /// # Errors
    ///
    /// Fails when the file exists but cannot be read.
    pub fn load(path: &Path) -> io::Result<Self> {
        let mut scalars = Self::default();
        let mut tail = Tail::new(path);
        let chunk = tail.read()?;
        scalars.extend_from_jsonl(&chunk.bytes);
        Ok(scalars)
    }

    /// Parse complete lines and append their values.
    pub fn extend_from_jsonl(&mut self, bytes: &[u8]) {
        let mut records = 0u64;
        let (mut first_time, mut last_time, mut last_step) =
            (self.first_time, self.last_time, self.last_step);
        let series = &mut self.series;
        let skipped = for_each_scalar_line(bytes, |step, t, values| {
            records += 1;
            first_time.get_or_insert(t);
            last_time = Some(t);
            last_step = Some(step);
            for (name, v) in values {
                if let Some(s) = series.get_mut(name.as_ref()) {
                    s.push(step, t, *v);
                } else {
                    let mut s = Series::default();
                    s.push(step, t, *v);
                    series.insert(name.to_string(), s);
                }
            }
        });
        self.records += records;
        self.skipped += skipped;
        self.first_time = first_time;
        self.last_time = last_time;
        self.last_step = last_step;
    }

    /// The history of one metric.
    pub fn get(&self, name: &str) -> Option<&Series> {
        self.series.get(name)
    }

    /// The names of all metrics, in order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.series.keys().map(String::as_str)
    }

    /// Whether no metric was logged.
    pub fn is_empty(&self) -> bool {
        self.series.is_empty()
    }
}

// ---------------------------------------------------------------------------
// Following a file as it grows
// ---------------------------------------------------------------------------

/// What [`Tail::read`] found since the previous call.
#[derive(Debug, Default)]
pub struct Chunk {
    /// Complete lines, each ending in a newline.
    pub bytes: Vec<u8>,
    /// The file shrank or was replaced: forget what was read before.
    pub reset: bool,
}

/// Reads a growing file incrementally, handing out only complete lines.
#[derive(Debug)]
pub struct Tail {
    path: PathBuf,
    offset: u64,
    carry: Vec<u8>,
}

impl Tail {
    /// Follow `path` from its beginning.
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self::from_offset(path, 0)
    }

    /// Start at a byte offset that is known to sit on a line boundary.
    pub fn from_offset(path: impl Into<PathBuf>, offset: u64) -> Self {
        Self {
            path: path.into(),
            offset,
            carry: Vec::new(),
        }
    }

    /// The file being followed.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Bytes consumed so far, including a pending partial line.
    pub fn offset(&self) -> u64 {
        self.offset
    }

    /// Read what was appended since the last call.
    ///
    /// A file that does not exist yet yields nothing. A last line still waiting
    /// for its newline is held back until the newline arrives.
    ///
    /// # Errors
    ///
    /// Fails when the file exists but cannot be read.
    pub fn read(&mut self) -> io::Result<Chunk> {
        let mut file = match File::open(&self.path) {
            Ok(f) => f,
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                let reset = self.offset > 0;
                self.offset = 0;
                self.carry.clear();
                return Ok(Chunk {
                    bytes: Vec::new(),
                    reset,
                });
            }
            Err(e) => return Err(e),
        };
        let len = file.metadata()?.len();
        let mut reset = false;
        if len < self.offset {
            self.offset = 0;
            self.carry.clear();
            reset = true;
        }
        if len == self.offset {
            return Ok(Chunk {
                bytes: Vec::new(),
                reset,
            });
        }
        file.seek(SeekFrom::Start(self.offset))?;
        let mut bytes = std::mem::take(&mut self.carry);
        // Only a hint: a size that does not fit is simply not reserved.
        bytes.reserve(usize::try_from(len - self.offset).unwrap_or(0));
        let read = file.read_to_end(&mut bytes)?;
        self.offset += read as u64;
        match bytes.iter().rposition(|&b| b == b'\n') {
            Some(pos) => self.carry = bytes.split_off(pos + 1),
            None => self.carry = std::mem::take(&mut bytes),
        }
        Ok(Chunk { bytes, reset })
    }
}

/// Parse every complete, valid line of a JSON Lines buffer.
pub fn parse_jsonl<T: DeserializeOwned>(bytes: &[u8]) -> Vec<T> {
    bytes
        .split(|&b| b == b'\n')
        .filter(|line| !line.iter().all(u8::is_ascii_whitespace))
        .filter_map(|line| serde_json::from_slice(line).ok())
        .collect()
}

/// Read a whole JSON Lines file. A missing file yields no records.
///
/// # Errors
///
/// Fails when the file exists but cannot be read. Lines that do not parse are
/// skipped, not reported.
pub fn read_jsonl<T: DeserializeOwned>(path: &Path) -> io::Result<Vec<T>> {
    let chunk = Tail::new(path).read()?;
    Ok(parse_jsonl(&chunk.bytes))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn lines(pieces: &[&str]) -> (Vec<String>, Option<String>) {
        let mut buffer = LineBuffer::default();
        let mut out = Vec::new();
        for piece in pieces {
            buffer.push(piece, |line| out.push(line));
        }
        (out, buffer.finish())
    }

    #[test]
    fn printed_pieces_become_lines() {
        assert_eq!(
            lines(&["epoch 1", " done\nepoch", " 2 done\n"]),
            (
                vec!["epoch 1 done".to_owned(), "epoch 2 done".to_owned()],
                None
            )
        );
        // A blank line is a line; text without a newline waits.
        assert_eq!(
            lines(&["a\n\nb"]),
            (vec!["a".to_owned(), String::new()], Some("b".to_owned()))
        );
        // Windows line ends.
        assert_eq!(
            lines(&["one\r\ntwo\r\n"]),
            (vec!["one".to_owned(), "two".to_owned()], None)
        );
        assert_eq!(lines(&[]), (Vec::new(), None));
    }

    #[test]
    fn a_progress_bar_leaves_only_its_last_state() {
        // Redrawn in place, as tqdm does it: return, then the new text.
        let (out, rest) = lines(&[
            "\r 10%|#   |",
            "\r 50%|##  |",
            "\r100%|####|",
            "\n",
            "done\n",
        ]);
        assert_eq!(out, ["100%|####|", "done"]);
        assert_eq!(rest, None);
        // Or the other way round: the text, then a return.
        let (out, rest) = lines(&["10%\r", "50%\r", "100%\r", "\n"]);
        assert_eq!(out, ["100%"]);
        assert_eq!(rest, None);
        // A bar that never finished is kept at the end of the run.
        let (out, rest) = lines(&["\r 10%", "\r 20%"]);
        assert!(out.is_empty());
        assert_eq!(rest.as_deref(), Some(" 20%"));
        // Ten hours of redrawing must not pile up.
        let mut buffer = LineBuffer::default();
        for i in 0..100_000 {
            buffer.push(&format!("\r{i} of 100000 [{}]", "#".repeat(60)), |_| {
                panic!("no line is complete yet")
            });
        }
        assert!(buffer.current.len() + buffer.shadow.len() < 300);
    }

    #[test]
    fn endless_lines_are_broken() {
        let mut buffer = LineBuffer::default();
        let mut out = Vec::new();
        for _ in 0..40 {
            buffer.push(&"x".repeat(1000), |line| out.push(line));
        }
        assert_eq!(out.len(), 2);
        assert!(out.iter().all(|l| l.len() > LineBuffer::MAX_LINE));
        assert!(out.iter().all(|l| l.len() <= LineBuffer::MAX_LINE + 1000));
    }

    #[test]
    fn output_records_are_compact() {
        let out = OutputRecord {
            t: 1.5,
            err: false,
            text: "loss 0.3".into(),
        };
        assert_eq!(
            serde_json::to_string(&out).unwrap(),
            r#"{"t":1.5,"text":"loss 0.3"}"#
        );
        let err: OutputRecord =
            serde_json::from_str(r#"{"t":2,"err":true,"text":"oops"}"#).unwrap();
        assert!(err.err);
    }

    fn line(step: u64, t: f64, values: &[(&str, f64)]) -> Vec<u8> {
        let owned: Vec<(String, f64)> = values.iter().map(|(k, v)| (k.to_string(), *v)).collect();
        let mut buf = Vec::new();
        write_scalar_line(&mut buf, step, t, &owned);
        buf
    }

    #[test]
    fn scalar_line_format_is_stable() {
        let buf = line(
            12,
            1_765_038_000.123_4,
            &[("train/loss", 0.25), ("acc", 1.0)],
        );
        assert_eq!(
            String::from_utf8(buf).unwrap(),
            "{\"s\":12,\"t\":1765038000.123,\"m\":{\"train/loss\":0.25,\"acc\":1.0}}\n"
        );
    }

    #[test]
    fn non_finite_values_round_trip() {
        let buf = line(
            0,
            1.0,
            &[
                ("nan", f64::NAN),
                ("up", f64::INFINITY),
                ("down", f64::NEG_INFINITY),
            ],
        );
        let text = String::from_utf8(buf.clone()).unwrap();
        assert!(text.contains("\"nan\":\"NaN\""), "{text}");
        assert!(text.contains("\"up\":\"Infinity\""), "{text}");
        assert!(text.contains("\"down\":\"-Infinity\""), "{text}");
        // It must also be valid JSON for any other tool.
        serde_json::from_str::<Value>(text.trim()).unwrap();

        let mut scalars = Scalars::default();
        scalars.extend_from_jsonl(&buf);
        assert!(scalars.get("nan").unwrap().values[0].is_nan());
        assert_eq!(scalars.get("up").unwrap().values[0], f64::INFINITY);
        assert_eq!(scalars.get("down").unwrap().values[0], f64::NEG_INFINITY);
    }

    #[test]
    fn values_keep_full_precision() {
        let v = 0.1 + 0.2;
        let buf = line(3, 2.0, &[("x", v), ("tiny", 1.5e-300), ("big", 1e300)]);
        let mut scalars = Scalars::default();
        scalars.extend_from_jsonl(&buf);
        assert_eq!(scalars.get("x").unwrap().values[0], v);
        assert_eq!(scalars.get("tiny").unwrap().values[0], 1.5e-300);
        assert_eq!(scalars.get("big").unwrap().values[0], 1e300);
    }

    #[test]
    fn names_with_escapes_and_unicode_survive() {
        let name = "weird \"name\"\\ with\ttab / λ";
        let buf = line(1, 2.0, &[(name, 7.0)]);
        let mut scalars = Scalars::default();
        scalars.extend_from_jsonl(&buf);
        assert_eq!(scalars.get(name).unwrap().values, vec![7.0]);
    }

    #[test]
    fn broken_and_unknown_content_is_skipped_not_fatal() {
        let mut buf = line(0, 1.0, &[("a", 1.0)]);
        buf.extend_from_slice(b"this is not json\n");
        buf.extend_from_slice(b"{\"s\":1,\"t\":2.0,\"m\":{\"a\":2,\"b\":null},\"future\":[1,2]}\n");
        buf.extend_from_slice(b"\n   \n");
        buf.extend_from_slice(b"{\"t\":2.0,\"m\":{}}\n");
        let mut scalars = Scalars::default();
        scalars.extend_from_jsonl(&buf);
        assert_eq!(scalars.records, 2);
        assert_eq!(scalars.skipped, 2);
        assert_eq!(scalars.get("a").unwrap().values, vec![1.0, 2.0]);
        assert_eq!(scalars.get("a").unwrap().steps, vec![0, 1]);
        assert!(scalars.get("b").unwrap().values[0].is_nan());
        assert_eq!(scalars.last_step, Some(1));
    }

    #[test]
    fn tail_only_returns_complete_lines() {
        let dir = std::env::temp_dir().join(format!("ounce-tail-{}", crate::util::random_id(8)));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("metrics.jsonl");
        let mut tail = Tail::new(&path);

        // Not there yet.
        let chunk = tail.read().unwrap();
        assert!(chunk.bytes.is_empty() && !chunk.reset);

        let mut file = File::create(&path).unwrap();
        file.write_all(b"{\"s\":0,\"t\":1,\"m\":{\"a\":1}}\n{\"s\":1,\"t\":2,\"m\":{\"a\"")
            .unwrap();
        file.flush().unwrap();
        let chunk = tail.read().unwrap();
        assert_eq!(chunk.bytes, b"{\"s\":0,\"t\":1,\"m\":{\"a\":1}}\n");

        // Nothing new: nothing returned, the partial line stays pending.
        assert!(tail.read().unwrap().bytes.is_empty());

        file.write_all(b":2}}\n").unwrap();
        file.flush().unwrap();
        let chunk = tail.read().unwrap();
        assert_eq!(chunk.bytes, b"{\"s\":1,\"t\":2,\"m\":{\"a\":2}}\n");

        // Truncation is reported so the consumer can start over.
        drop(file);
        std::fs::write(&path, b"{\"s\":9,\"t\":3,\"m\":{\"a\":9}}\n").unwrap();
        let chunk = tail.read().unwrap();
        assert!(chunk.reset);
        assert_eq!(chunk.bytes, b"{\"s\":9,\"t\":3,\"m\":{\"a\":9}}\n");

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn events_round_trip() {
        let ev = EventRecord {
            t: 10.5,
            s: Some(3),
            level: Level::Warn,
            msg: "learning rate dropped".into(),
            data: serde_json::json!({"lr": 0.0001}),
        };
        let text = serde_json::to_string(&ev).unwrap();
        let back: Vec<EventRecord> = parse_jsonl(format!("{text}\ngarbage\n").as_bytes());
        assert_eq!(back, vec![ev]);
        assert_eq!("WARNING".parse::<Level>().unwrap(), Level::Warn);
        assert!("loud".parse::<Level>().is_err());
    }
}
