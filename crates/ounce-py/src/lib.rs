//! The native half of the `ounce` Python package.
//!
//! Only what must be fast or must run without the interpreter lock lives
//! here: logging, hashing, tensor statistics and the command line. The
//! friendly API on top of it is plain Python in `python/ounce/`.

use std::path::PathBuf;
use std::time::Duration;

use ounce::{ArtifactOptions, Dtype, Level, Run, Status, TensorStats};
use pyo3::create_exception;
use pyo3::exceptions::{PyException, PyOSError, PyTypeError, PyValueError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyFloat, PyInt};
use serde_json::{Map, Value};

create_exception!(
    _ounce,
    OunceError,
    PyException,
    "Raised when a run cannot be created, found or written."
);

#[expect(
    clippy::needless_pass_by_value,
    reason = "used with `map_err`, which hands the error over"
)]
fn to_py_err(error: ounce::Error) -> PyErr {
    match &error {
        ounce::Error::Invalid(_) => PyValueError::new_err(error.to_string()),
        ounce::Error::Io { .. } => PyOSError::new_err(error.to_string()),
        _ => OunceError::new_err(error.to_string()),
    }
}

/// Parse a JSON object passed from Python, where `None` means "nothing".
fn json_object(text: Option<&str>, what: &str) -> PyResult<Map<String, Value>> {
    match text {
        None => Ok(Map::new()),
        Some(text) => match serde_json::from_str::<Value>(text) {
            Ok(Value::Object(map)) => Ok(map),
            Ok(_) => Err(PyTypeError::new_err(format!(
                "{what} must be a mapping from names to values"
            ))),
            Err(e) => Err(PyValueError::new_err(format!(
                "{what} is not valid JSON: {e}"
            ))),
        },
    }
}

fn json_value(text: Option<&str>, what: &str) -> PyResult<Value> {
    match text {
        None => Ok(Value::Null),
        Some(text) => serde_json::from_str(text)
            .map_err(|e| PyValueError::new_err(format!("{what} is not valid JSON: {e}"))),
    }
}

/// Turn `{"train": {"loss": 0.3}, "lr": 1e-3}` into `train/loss` and `lr`.
fn flatten(prefix: &str, data: &Bound<'_, PyDict>, out: &mut Vec<(String, f64)>) -> PyResult<()> {
    for (key, value) in data.iter() {
        let key: String = key.extract().map_err(|_| {
            PyTypeError::new_err(format!(
                "metric names must be strings, got {}",
                type_name(&key)
            ))
        })?;
        let name = if prefix.is_empty() {
            key
        } else {
            format!("{prefix}/{key}")
        };
        if let Ok(nested) = value.cast::<PyDict>() {
            flatten(&name, nested, out)?;
            continue;
        }
        match number(&value) {
            Ok(number) => out.push((name, number)),
            Err(cause) => {
                return Err(PyTypeError::new_err(format!(
                    "cannot log '{name}': expected a number, got {} ({}). \
                     Text belongs in run.event(), arrays in run.log_histogram().",
                    type_name(&value),
                    cause.value(value.py())
                )));
            }
        }
    }
    Ok(())
}

/// A value as a float, with `float()` semantics: Python and NumPy numbers,
/// and one-element tensors of any framework that implements `__float__`.
fn number(value: &Bound<'_, PyAny>) -> PyResult<f64> {
    // Plain numbers, by far the common case, take the direct route.
    if value.is_instance_of::<PyFloat>() || value.is_instance_of::<PyInt>() {
        return value.extract::<f64>();
    }
    // A tensor that still tracks gradients (the loss, straight out of the
    // training step) must be detached before it is read; PyTorch warns
    // otherwise. Things without `detach` are converted as they are.
    match value.getattr(intern!(value.py(), "detach")) {
        Ok(detach) => detach.call0()?.extract::<f64>(),
        Err(_) => value.extract::<f64>(),
    }
}

fn type_name(value: &Bound<'_, PyAny>) -> String {
    value
        .get_type()
        .name()
        .map_or_else(|_| "an object".to_owned(), |name| name.to_string())
}

/// A run being recorded. Created by `ounce.init`; use the wrapper it returns.
#[pyclass(module = "ounce._ounce", name = "Run", frozen)]
struct PyRun {
    run: Run,
}

#[pymethods]
impl PyRun {
    #[staticmethod]
    #[pyo3(signature = (
        *,
        project = None,
        name = None,
        dir = None,
        id = None,
        resume = None,
        resume_if_exists = false,
        config = None,
        tags = Vec::new(),
        notes = None,
        command = None,
        env = None,
        capture_git = true,
        system_interval = 10.0,
        flush_interval = 0.5,
        total_steps = None,
        code_dir = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn start(
        py: Python<'_>,
        project: Option<String>,
        name: Option<String>,
        dir: Option<PathBuf>,
        id: Option<String>,
        resume: Option<String>,
        resume_if_exists: bool,
        config: Option<&str>,
        tags: Vec<String>,
        notes: Option<String>,
        command: Option<Vec<String>>,
        env: Option<&str>,
        capture_git: bool,
        system_interval: f64,
        flush_interval: f64,
        total_steps: Option<u64>,
        code_dir: Option<PathBuf>,
    ) -> PyResult<Self> {
        let config = json_object(config, "config")?;
        let env = json_object(env, "env")?;
        if !flush_interval.is_finite() || flush_interval <= 0.0 {
            return Err(PyValueError::new_err(
                "flush_interval must be a positive number of seconds",
            ));
        }
        if system_interval.is_nan() || system_interval < 0.0 {
            return Err(PyValueError::new_err(
                "system_interval must be a number of seconds, or 0 to turn sampling off",
            ));
        }
        let mut init = ounce::Init::new()
            .config(Value::Object(config))
            .tags(tags)
            .capture_git(capture_git)
            .system_interval(
                (system_interval > 0.0 && system_interval.is_finite())
                    .then(|| Duration::from_secs_f64(system_interval)),
            )
            .flush_interval(Duration::from_secs_f64(flush_interval.min(3600.0)));
        if let Some(project) = project {
            init = init.project(project);
        }
        if let Some(name) = name {
            init = init.name(name);
        }
        if let Some(dir) = dir {
            init = init.store(dir);
        }
        if let Some(id) = id {
            init = init.id(id);
        }
        if let Some(reference) = resume {
            init = init.resume(reference);
        } else if resume_if_exists {
            init = init.resume_if_exists(true);
        }
        if let Some(notes) = notes {
            init = init.notes(notes);
        }
        if let Some(command) = command {
            init = init.command(command);
        }
        if let Some(steps) = total_steps {
            init = init.total_steps(steps);
        }
        if let Some(dir) = code_dir {
            init = init.code_dir(dir);
        }
        for (key, value) in env {
            init = init.env(key, value);
        }
        let run = py.detach(|| init.start()).map_err(to_py_err)?;
        Ok(Self { run })
    }

    #[getter]
    fn id(&self) -> &str {
        self.run.id()
    }

    #[getter]
    fn name(&self) -> &str {
        self.run.name()
    }

    #[getter]
    fn project(&self) -> &str {
        self.run.project()
    }

    /// The directory holding this run's files.
    #[getter]
    fn dir(&self) -> PathBuf {
        self.run.dir().to_path_buf()
    }

    /// The store the run belongs to.
    #[getter]
    fn store(&self) -> PathBuf {
        self.run.store().root().to_path_buf()
    }

    /// Step of the most recent `log`, or `None` before the first.
    #[getter]
    fn step(&self) -> Option<u64> {
        self.run.step()
    }

    #[getter]
    fn active(&self) -> bool {
        self.run.is_active()
    }

    /// Log a dict of numbers. Returns the step used.
    #[pyo3(signature = (data, step = None))]
    fn log(&self, data: &Bound<'_, PyDict>, step: Option<u64>) -> PyResult<u64> {
        let mut values = Vec::with_capacity(data.len());
        flatten("", data, &mut values)?;
        Ok(self.run.log_values(step, values))
    }

    #[pyo3(signature = (message, level = "info", data = None))]
    fn event(&self, message: String, level: &str, data: Option<&str>) -> PyResult<()> {
        let level: Level = level.parse().map_err(PyValueError::new_err)?;
        self.run
            .event_with(level, message, json_value(data, "event fields")?);
        Ok(())
    }

    /// Record statistics of a tensor given as raw little-endian floats.
    #[pyo3(signature = (name, kind, data, dtype, shape, step = None, bins = ounce::DEFAULT_BINS))]
    #[allow(clippy::too_many_arguments)]
    fn log_tensor(
        &self,
        py: Python<'_>,
        name: String,
        kind: String,
        data: &Bound<'_, PyBytes>,
        dtype: &str,
        shape: Vec<u64>,
        step: Option<u64>,
        bins: usize,
    ) -> PyResult<()> {
        let dtype = Dtype::parse(dtype).map_err(to_py_err)?;
        let bytes = data.as_bytes();
        let stats = py
            .detach(|| TensorStats::from_le_bytes(bytes, dtype, bins))
            .map_err(to_py_err)?;
        self.run.log_tensor_stats(name, kind, shape, stats, step);
        Ok(())
    }

    /// Attach a file or directory. Returns the artifact record as JSON.
    #[pyo3(signature = (path, name = None, kind = "file", aliases = Vec::new(), metadata = None, copy = true, step = None))]
    #[expect(
        clippy::too_many_arguments,
        clippy::needless_pass_by_value,
        reason = "the arguments mirror the Python signature, and PyO3 extracts them by value"
    )]
    fn log_artifact(
        &self,
        py: Python<'_>,
        path: PathBuf,
        name: Option<String>,
        kind: &str,
        aliases: Vec<String>,
        metadata: Option<&str>,
        copy: bool,
        step: Option<u64>,
    ) -> PyResult<String> {
        let options = ArtifactOptions {
            name,
            kind: kind.to_owned(),
            aliases,
            metadata: json_value(metadata, "artifact metadata")?,
            store: copy,
            step,
        };
        let record = py
            .detach(|| self.run.log_artifact(&path, options))
            .map_err(to_py_err)?;
        serde_json::to_string(&record).map_err(|e| OunceError::new_err(e.to_string()))
    }

    fn set_config(&self, config: &str) -> PyResult<()> {
        self.run.set_config(json_object(Some(config), "config")?);
        Ok(())
    }

    fn set_summary(&self, summary: &str) -> PyResult<()> {
        self.run.set_summary(json_object(Some(summary), "summary")?);
        Ok(())
    }

    fn set_tags(&self, tags: Vec<String>) {
        self.run.set_tags(tags);
    }

    /// Record text the program printed, in whatever pieces it came.
    fn write_output(&self, err: bool, text: &str) {
        self.run.write_output(err, text);
    }

    /// Whether `ounce stop` asked this run to stop.
    fn should_stop(&self) -> bool {
        self.run.should_stop()
    }

    /// The reason given with the request to stop, or `None` without one.
    #[getter]
    fn stop_reason(&self) -> Option<String> {
        self.run.stop_reason()
    }

    fn set_total_steps(&self, steps: u64) {
        self.run.set_total_steps(steps);
    }

    /// Record the installed packages, one `name==version` per line.
    fn record_packages(&self, requirements: String) {
        self.run.record_packages(requirements);
    }

    fn set_notes(&self, notes: String) {
        self.run.set_notes(notes);
    }

    /// Wait until everything logged so far is on disk.
    fn flush(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.run.flush()).map_err(to_py_err)
    }

    #[pyo3(signature = (status = "finished", error = None))]
    fn finish(&self, py: Python<'_>, status: &str, error: Option<String>) -> PyResult<()> {
        let status: Status = status.parse().map_err(PyValueError::new_err)?;
        py.detach(|| self.run.finish_with(status, error))
            .map_err(to_py_err)
    }

    /// Make this handle inert without ending the run (the child of a fork).
    fn detach(&self) {
        self.run.detach();
    }

    fn __repr__(&self) -> String {
        format!(
            "<ounce run {} ({}) in {}>",
            self.run.name(),
            self.run.id(),
            self.run.project()
        )
    }
}

/// Statistics of raw little-endian floats, as a JSON string.
#[pyfunction]
#[pyo3(signature = (data, dtype, bins = ounce::DEFAULT_BINS))]
fn tensor_stats(
    py: Python<'_>,
    data: &Bound<'_, PyBytes>,
    dtype: &str,
    bins: usize,
) -> PyResult<String> {
    let dtype = Dtype::parse(dtype).map_err(to_py_err)?;
    let bytes = data.as_bytes();
    let stats = py
        .detach(|| TensorStats::from_le_bytes(bytes, dtype, bins))
        .map_err(to_py_err)?;
    serde_json::to_string(&stats).map_err(|e| OunceError::new_err(e.to_string()))
}

/// Run the `ounce` command line with the given arguments (program name
/// first). Returns the exit code.
#[pyfunction]
fn cli_main(py: Python<'_>, args: Vec<String>) -> i32 {
    py.detach(|| ounce_cli::main_with_args(args))
}

#[pymodule]
fn _ounce(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyRun>()?;
    module.add_function(wrap_pyfunction!(tensor_stats, module)?)?;
    module.add_function(wrap_pyfunction!(cli_main, module)?)?;
    module.add("Error", module.py().get_type::<OunceError>())?;
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    module.add("STORE_DIR", ounce::STORE_DIR)?;
    Ok(())
}
