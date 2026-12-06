//! Background sampling of CPU, memory and GPU load while a run is active.

use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError, SyncSender, TrySendError};
use std::thread;
use std::time::Duration;

use crate::run::Msg;
use crate::util::now;

/// Handle to the sampling thread. Dropping it asks the thread to stop.
pub(crate) struct Sampler {
    _stop: mpsc::Sender<()>,
}

impl Sampler {
    /// Start sampling every `interval`. Samples go to the run's writer.
    ///
    /// The thread is never joined: a GPU query that hangs on a broken driver
    /// must not be able to hold up the end of a run.
    pub(crate) fn spawn(
        interval: Duration,
        tx: SyncSender<Msg>,
        last_step: Arc<AtomicI64>,
    ) -> Option<Sampler> {
        let (stop_tx, stop_rx) = mpsc::channel::<()>();
        thread::Builder::new()
            .name("ounce-system".into())
            .spawn(move || {
                let mut probe = Probe::new();
                // The first reading comes early so short runs get one too;
                // CPU usage needs a little time to have something to compare.
                let mut wait = interval.min(Duration::from_secs(2));
                loop {
                    match stop_rx.recv_timeout(wait) {
                        Err(RecvTimeoutError::Timeout) => {}
                        _ => return,
                    }
                    wait = interval;
                    let values = probe.sample();
                    if values.is_empty() {
                        continue;
                    }
                    let msg = Msg::System {
                        step: last_step.load(Ordering::Relaxed).max(0) as u64,
                        t: now(),
                        values,
                    };
                    match tx.try_send(msg) {
                        // A full queue means training is logging flat out;
                        // one missed sample is the right thing to drop.
                        Ok(()) | Err(TrySendError::Full(_)) => {}
                        Err(TrySendError::Disconnected(_)) => return,
                    }
                }
            })
            .ok()?;
        Some(Sampler { _stop: stop_tx })
    }
}

struct Probe {
    #[cfg(feature = "system")]
    host: Option<host::Host>,
    gpu: bool,
}

impl Probe {
    fn new() -> Probe {
        Probe {
            #[cfg(feature = "system")]
            host: host::Host::new(),
            gpu: true,
        }
    }

    fn sample(&mut self) -> Vec<(String, f64)> {
        let mut values = Vec::with_capacity(16);
        #[cfg(feature = "system")]
        if let Some(host) = &mut self.host {
            host.sample(&mut values);
        }
        if self.gpu {
            match query_nvidia_smi() {
                Some(output) => values.extend(parse_nvidia_smi(&output)),
                // No NVIDIA tooling here: stop asking.
                None => self.gpu = false,
            }
        }
        values
    }
}

#[cfg(feature = "system")]
mod host {
    use sysinfo::{Pid, ProcessRefreshKind, ProcessesToUpdate, System};

    const GB: f64 = 1024.0 * 1024.0 * 1024.0;

    pub(super) struct Host {
        system: System,
        pid: Option<Pid>,
    }

    impl Host {
        pub(super) fn new() -> Option<Host> {
            let mut host = Host {
                system: System::new().ok()?,
                pid: sysinfo::get_current_pid().ok(),
            };
            // Prime the counters: usage is the change since the last refresh.
            host.refresh();
            Some(host)
        }

        fn refresh(&mut self) {
            self.system.refresh_cpu_usage();
            self.system.refresh_memory();
            if let Some(pid) = self.pid {
                self.system.refresh_processes_specifics(
                    ProcessesToUpdate::Some(&[pid]),
                    false,
                    ProcessRefreshKind::nothing().with_cpu().with_memory(),
                );
            }
        }

        pub(super) fn sample(&mut self, values: &mut Vec<(String, f64)>) {
            self.refresh();
            values.push(("cpu".into(), self.system.global_cpu_usage() as f64));
            let total = self.system.total_memory() as f64;
            let used = self.system.used_memory() as f64;
            if total > 0.0 {
                values.push(("mem".into(), 100.0 * used / total));
                values.push(("mem_gb".into(), used / GB));
            }
            if let Some(process) = self.pid.and_then(|pid| self.system.process(pid)) {
                // Percent of one core: a process using four cores reads 400.
                values.push(("proc/cpu".into(), process.cpu_usage() as f64));
                values.push(("proc/rss_gb".into(), process.memory() as f64 / GB));
            }
        }
    }
}

fn query_nvidia_smi() -> Option<String> {
    let output = Command::new("nvidia-smi")
        .args([
            "--query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
            "--format=csv,noheader,nounits",
        ])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).into_owned())
}

/// Turn `nvidia-smi --format=csv,noheader,nounits` output into metrics.
/// Fields a card does not report (`[N/A]`) are left out.
pub(crate) fn parse_nvidia_smi(output: &str) -> Vec<(String, f64)> {
    let mut values = Vec::new();
    for line in output.lines() {
        let fields: Vec<&str> = line.split(',').map(str::trim).collect();
        let [index, util, mem_used, mem_total, temp, power] = fields.as_slice() else {
            continue;
        };
        let Ok(index) = index.parse::<u32>() else {
            continue;
        };
        let number = |s: &str| s.parse::<f64>().ok().filter(|v| v.is_finite());
        let mut push = |name: &str, v: Option<f64>| {
            if let Some(v) = v {
                values.push((format!("gpu{index}/{name}"), v));
            }
        };
        push("util", number(util));
        let (used, total) = (number(mem_used), number(mem_total));
        // nvidia-smi reports MiB.
        push("mem_gb", used.map(|v| v / 1024.0));
        push(
            "mem",
            used.zip(total)
                .filter(|(_, total)| *total > 0.0)
                .map(|(used, total)| 100.0 * used / total),
        );
        push("temp", number(temp));
        push("power", number(power));
    }
    values
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_nvidia_smi_csv() {
        let out = "0, 35, 2048, 24564, 55, 120.50\n1, [N/A], 512, 8192, [N/A], [N/A]\n";
        let values = parse_nvidia_smi(out);
        let get = |name: &str| {
            values
                .iter()
                .find(|(k, _)| k == name)
                .map(|(_, v)| *v)
        };
        assert_eq!(get("gpu0/util"), Some(35.0));
        assert_eq!(get("gpu0/mem_gb"), Some(2.0));
        assert!((get("gpu0/mem").unwrap() - 100.0 * 2048.0 / 24564.0).abs() < 1e-9);
        assert_eq!(get("gpu0/temp"), Some(55.0));
        assert_eq!(get("gpu0/power"), Some(120.5));
        assert_eq!(get("gpu1/util"), None);
        assert_eq!(get("gpu1/mem_gb"), Some(0.5));
        assert_eq!(get("gpu1/temp"), None);
    }

    #[test]
    fn ignores_unexpected_output() {
        assert!(parse_nvidia_smi("").is_empty());
        assert!(parse_nvidia_smi("NVIDIA-SMI has failed because it couldn't communicate\n").is_empty());
        assert!(parse_nvidia_smi("x, 1, 2, 3, 4, 5\n").is_empty());
    }
}
