//! End-to-end behaviour of writing runs and reading them back.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use ounce::{
    ArtifactOptions, Error, Init, Level, RunInfo, Status, Store, Summary, TensorStats, pick,
    update_meta,
};
use serde_json::json;

/// A store directory under `target/tmp` that is removed when dropped.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Scratch {
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!(
            "{name}-{}-{:x}",
            std::process::id(),
            nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        Scratch(dir)
    }

    fn store(&self) -> PathBuf {
        self.0.join("store")
    }

    fn init(&self, project: &str) -> Init {
        ounce::init(project)
            .store(self.store())
            .capture_git(false)
            .system_interval(None)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn nanos() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos()
}

fn only_run(store: &Store) -> RunInfo {
    let mut runs = store.runs().unwrap();
    assert_eq!(runs.len(), 1);
    runs.remove(0)
}

#[test]
fn a_finished_run_reads_back_exactly_what_was_logged() {
    let scratch = Scratch::new("exact");
    let run = scratch
        .init("mnist")
        .name("baseline")
        .config(json!({"lr": 0.001, "model": {"layers": [64, 64]}}))
        .tags(["a", "b", "a"])
        .notes("first try")
        .env("python", "3.13")
        .command(vec!["train".into(), "--fast".into()])
        .start()
        .unwrap();
    assert_eq!(run.project(), "mnist");
    assert_eq!(run.name(), "baseline");
    assert_eq!(run.step(), None);

    for step in 0..100u64 {
        let loss = 1.0 / (step as f64 + 1.0);
        run.log([("train/loss", loss), ("train/acc", 1.0 - loss)]);
        if step % 25 == 0 {
            run.log_at(step, [("val/loss", loss * 2.0)]);
        }
    }
    run.event(Level::Info, "epoch done");
    run.event_with(Level::Warn, "lr dropped", json!({"lr": 0.0001}));
    run.update_summary(json!({"best_acc": 0.99}).as_object().unwrap().clone());
    assert_eq!(run.step(), Some(99));
    let id = run.id().to_owned();
    run.finish().unwrap();
    run.finish().unwrap(); // idempotent
    assert!(!run.is_active());

    let store = Store::find(Some(&scratch.store())).unwrap();
    let info = only_run(&store);
    assert_eq!(info.id(), id);
    assert_eq!(info.status(), Status::Finished);
    assert_eq!(info.meta.name, "baseline");
    assert_eq!(info.meta.tags, ["a", "b"]);
    assert_eq!(info.meta.notes, "first try");
    assert_eq!(info.meta.config["model"]["layers"], json!([64, 64]));
    assert_eq!(info.meta.summary["best_acc"], json!(0.99));
    assert_eq!(info.meta.env["python"], json!("3.13"));
    assert_eq!(info.meta.command, ["train", "--fast"]);
    assert_eq!(info.meta.pid, std::process::id());
    assert!(info.meta.ended.unwrap() >= info.meta.created);
    assert!(info.runtime() >= 0.0 && info.runtime() < 60.0);
    assert_eq!(info.last_step(), Some(99));

    let scalars = info.scalars().unwrap();
    assert_eq!(scalars.skipped, 0);
    assert_eq!(scalars.records, 104);
    let loss = scalars.get("train/loss").unwrap();
    assert_eq!(loss.steps, (0..100).collect::<Vec<u64>>());
    for (step, v) in loss.steps.iter().zip(&loss.values) {
        assert_eq!(*v, 1.0 / (*step as f64 + 1.0));
    }
    assert_eq!(scalars.get("val/loss").unwrap().steps, [0, 25, 50, 75]);
    assert!(loss.times.windows(2).all(|w| w[0] <= w[1]));

    let summary = &info.summary;
    assert_eq!(summary.records, 104);
    let digest = &summary.metrics["train/loss"];
    assert_eq!(digest.last.0, 0.01);
    assert_eq!((digest.min(), digest.min_step), (Some(0.01), 99));
    assert_eq!((digest.max(), digest.max_step), (Some(1.0), 0));
    assert_eq!(digest.count, 100);

    let events = info.events().unwrap();
    assert_eq!(events.len(), 2);
    assert_eq!(events[0].msg, "epoch done");
    assert_eq!(events[0].s, Some(99));
    assert_eq!(events[1].level, Level::Warn);
    assert_eq!(events[1].data["lr"], json!(0.0001));

    // The store keeps itself out of version control by default.
    assert!(scratch.store().join(".gitignore").is_file());
}

#[test]
fn the_digest_on_disk_matches_a_full_rescan() {
    let scratch = Scratch::new("digest");
    let run = scratch.init("p").start().unwrap();
    for step in 0..2000u64 {
        let x = step as f64;
        run.log([("a", (x * 0.37).sin()), ("b", x * x)]);
        if step == 700 {
            run.log_at(step, [("a", f64::NAN), ("c", f64::INFINITY)]);
        }
    }
    run.finish().unwrap();

    let dir = run.dir().to_path_buf();
    let cached = Summary::load(&dir).unwrap();
    fs::remove_file(dir.join("summary.json")).unwrap();
    let rescanned = Summary::load(&dir).unwrap();
    assert_eq!(
        cached.metrics_len,
        fs::metadata(dir.join("metrics.jsonl")).unwrap().len()
    );
    assert_eq!(cached.records, rescanned.records);
    assert_eq!(cached.step, rescanned.step);
    assert_eq!(cached.metrics.len(), 3);
    for (name, digest) in &cached.metrics {
        let other = &rescanned.metrics[name];
        // NaN never equals itself, so compare field by field.
        assert_eq!(digest.count, other.count, "{name}");
        assert_eq!(digest.nonfinite, other.nonfinite, "{name}");
        assert_eq!(digest.min(), other.min(), "{name}");
        assert_eq!(digest.max(), other.max(), "{name}");
        assert_eq!(digest.sum, other.sum, "{name}");
        assert_eq!(digest.last_step, other.last_step, "{name}");
    }
    assert_eq!(cached.metrics["a"].nonfinite, 1);
    assert_eq!(cached.metrics["c"].count, 0);
    assert_eq!(cached.metrics["c"].min(), None);
}

#[test]
fn steps_count_up_and_follow_explicit_steps() {
    let scratch = Scratch::new("steps");
    let run = scratch.init("p").start().unwrap();
    assert_eq!(run.log([("x", 1.0)]), 0);
    assert_eq!(run.log([("x", 1.0)]), 1);
    assert_eq!(run.log_at(10, [("x", 1.0)]), 10);
    assert_eq!(run.log([("x", 1.0)]), 11);
    // Nothing to log: nothing happens.
    assert_eq!(run.log(Vec::<(String, f64)>::new()), 11);
    assert_eq!(run.log([("x", 1.0)]), 12);
    // Going backwards is allowed; the next automatic step follows it.
    assert_eq!(run.log_at(3, [("x", 1.0)]), 3);
    assert_eq!(run.log([("x", 1.0)]), 4);
    run.finish().unwrap();
    // After the end, logging is a quiet no-op.
    assert_eq!(run.log([("x", 1.0)]), 4);

    let steps = only_run(run.store()).scalars().unwrap().series["x"]
        .steps
        .clone();
    assert_eq!(steps, [0, 1, 10, 11, 12, 3, 4]);
}

#[test]
fn many_threads_logging_at_once_lose_nothing() {
    let scratch = Scratch::new("threads");
    let run = scratch.init("p").start().unwrap();
    const THREADS: u64 = 8;
    const PER_THREAD: u64 = 5000;
    let handles: Vec<_> = (0..THREADS)
        .map(|thread| {
            let run = run.clone();
            std::thread::spawn(move || {
                for i in 0..PER_THREAD {
                    run.log_at(
                        i,
                        [(format!("t{thread}"), i as f64), ("shared".into(), 1.0)],
                    );
                }
            })
        })
        .collect();
    for handle in handles {
        handle.join().unwrap();
    }
    run.finish().unwrap();

    let info = only_run(run.store());
    let scalars = info.scalars().unwrap();
    assert_eq!(scalars.skipped, 0);
    assert_eq!(scalars.records, THREADS * PER_THREAD);
    assert_eq!(scalars.series["shared"].len() as u64, THREADS * PER_THREAD);
    for thread in 0..THREADS {
        let series = &scalars.series[&format!("t{thread}")];
        // Each thread's own values arrive complete and in order.
        assert_eq!(
            series.values,
            (0..PER_THREAD).map(|i| i as f64).collect::<Vec<_>>()
        );
    }
    assert_eq!(info.summary.records, THREADS * PER_THREAD);
    assert_eq!(info.summary.metrics["shared"].count, THREADS * PER_THREAD);
}

#[test]
fn a_running_run_can_be_read_while_it_is_written() {
    let scratch = Scratch::new("live");
    let run = scratch
        .init("p")
        .flush_interval(Duration::from_millis(20))
        .start()
        .unwrap();
    let store = Store::at(scratch.store());

    // Visible, and alive, before anything is logged.
    let info = only_run(&store);
    assert_eq!(info.status(), Status::Running);
    assert!(info.scalars().unwrap().is_empty());
    assert_eq!(info.last_step(), None);

    for i in 0..50 {
        run.log([("loss", i as f64)]);
    }
    run.flush().unwrap();
    let info = only_run(&store);
    assert_eq!(info.status(), Status::Running);
    assert_eq!(info.scalars().unwrap().series["loss"].len(), 50);
    assert_eq!(info.summary.metrics["loss"].last.0, 49.0);
    assert!(info.runtime() >= 0.0);

    // Without an explicit flush the data still lands within the interval.
    run.log([("loss", 50.0)]);
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    loop {
        if only_run(&store).scalars().unwrap().series["loss"].len() == 51 {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "value never reached the disk"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    run.finish().unwrap();
}

#[test]
fn a_run_whose_process_is_gone_reads_as_crashed() {
    let scratch = Scratch::new("crash");
    let run = scratch.init("p").start().unwrap();
    run.log([("loss", 1.0)]);
    run.finish().unwrap();
    let dir = run.dir().to_path_buf();
    let finished = RunInfo::load(&dir).unwrap();
    let ended = finished.meta.ended.unwrap();

    // A process id that certainly belongs to nobody any more.
    let mut child = std::process::Command::new("true").spawn().unwrap();
    let dead_pid = child.id();
    child.wait().unwrap();

    // Same machine, process gone: crashed at once, however fresh the heartbeat.
    update_meta(&dir, |m| {
        m.status = Status::Running;
        m.ended = None;
        m.pid = dead_pid;
        m.runtime = 0.0;
    })
    .unwrap();
    let info = RunInfo::load(&dir).unwrap();
    assert_eq!(
        info.status_at(info.summary.heartbeat + 1.0),
        Status::Crashed
    );
    // Its runtime stops at the last sign of life instead of growing forever.
    let runtime = info.runtime_at(ended + 10_000.0);
    assert!((0.0..5.0).contains(&runtime), "{runtime}");

    // Another machine: only the heartbeat can tell.
    update_meta(&dir, |m| m.host = "some-other-host".into()).unwrap();
    let info = RunInfo::load(&dir).unwrap();
    let beat = info.summary.heartbeat;
    assert_eq!(info.status_at(beat + 5.0), Status::Running);
    assert_eq!(
        info.status_at(beat + ounce::STALE_AFTER_SECS + 1.0),
        Status::Crashed
    );

    // This machine, live process (ours): running while the heartbeat is fresh.
    update_meta(&dir, |m| {
        m.host = ounce::hostname().to_owned();
        m.pid = std::process::id();
    })
    .unwrap();
    let info = RunInfo::load(&dir).unwrap();
    assert_eq!(info.status_at(beat + 5.0), Status::Running);
    assert_eq!(info.status_at(beat + 3600.0), Status::Crashed);
}

#[test]
fn dropping_the_last_handle_ends_the_run_and_a_panic_fails_it() {
    let scratch = Scratch::new("drop");
    let run = scratch.init("p").name("dropped").start().unwrap();
    run.log([("x", 1.0)]);
    let clone = run.clone();
    drop(run);
    let store = Store::at(scratch.store());
    assert_eq!(store.resolve("dropped").unwrap().status(), Status::Running);
    clone.log([("x", 2.0)]);
    drop(clone);
    let info = store.resolve("dropped").unwrap();
    assert_eq!(info.status(), Status::Finished);
    assert_eq!(info.scalars().unwrap().series["x"].values, [1.0, 2.0]);

    let run = scratch.init("p").name("panicked").start().unwrap();
    let result = std::thread::spawn(move || {
        run.log([("x", 1.0)]);
        panic!("training blew up");
    })
    .join();
    assert!(result.is_err());
    let info = store.resolve("panicked").unwrap();
    assert_eq!(info.status(), Status::Failed);
    assert!(info.meta.error.as_deref().unwrap().contains("panicked"));
    assert_eq!(info.scalars().unwrap().series["x"].values, [1.0]);

    let run = scratch.init("p").name("explicit").start().unwrap();
    run.fail("out of memory").unwrap();
    let info = store.resolve("explicit").unwrap();
    assert_eq!(info.status(), Status::Failed);
    assert_eq!(info.meta.error.as_deref(), Some("out of memory"));
    assert!(run.finish_with(Status::Crashed, None).is_err());
}

#[test]
fn resume_continues_the_same_run() {
    let scratch = Scratch::new("resume");
    let first = scratch
        .init("p")
        .id("job-42")
        .config(json!({"lr": 0.1, "epochs": 1}))
        .tag("a")
        .start()
        .unwrap();
    for i in 0..10 {
        first.log([("loss", 10.0 - i as f64)]);
    }
    first.finish().unwrap();
    let dir = first.dir().to_path_buf();
    let first_runtime = RunInfo::load(&dir).unwrap().meta.runtime;

    // The same id cannot be created twice...
    let clash = scratch.init("p").id("job-42").start().unwrap_err();
    assert!(clash.to_string().contains("already exists"), "{clash}");

    // ...but it can be resumed, here after a simulated torn final line.
    let mut bytes = fs::read(dir.join("metrics.jsonl")).unwrap();
    bytes.extend_from_slice(b"{\"s\":10,\"t\":1.0,\"m\":{\"lo");
    fs::write(dir.join("metrics.jsonl"), bytes).unwrap();

    std::thread::sleep(Duration::from_millis(20));
    let second = scratch
        .init("ignored-on-resume")
        .id("job-42")
        .resume_if_exists(true)
        .config(json!({"epochs": 2}))
        .tag("b")
        .start()
        .unwrap();
    assert_eq!(second.id(), "job-42");
    assert_eq!(second.project(), "p");
    assert_eq!(second.step(), Some(9));
    assert_eq!(second.log([("loss", 0.5)]), 10);
    second.finish().unwrap();

    let info = RunInfo::load(&dir).unwrap();
    assert_eq!(info.meta.resumes, 1);
    assert_eq!(
        info.meta.config,
        *json!({"lr": 0.1, "epochs": 2}).as_object().unwrap()
    );
    assert_eq!(info.meta.tags, ["a", "b"]);
    assert!(info.meta.runtime >= first_runtime);
    assert!(info.meta.started > info.meta.created);
    let scalars = info.scalars().unwrap();
    assert_eq!(scalars.skipped, 1, "the torn line is skipped, not merged");
    assert_eq!(scalars.series["loss"].steps, (0..=10).collect::<Vec<u64>>());
    assert_eq!(info.summary.records, 11);
    assert_eq!(info.summary.metrics["loss"].min(), Some(0.5));
    assert_eq!(info.summary.metrics["loss"].max(), Some(10.0));
    assert_eq!(Store::at(scratch.store()).runs().unwrap().len(), 1);

    // By reference, and creating when nothing exists yet.
    let third = scratch.init("p").resume("job-4").start().unwrap();
    assert_eq!(third.log([("loss", 0.25)]), 11);
    // A run that is being written cannot be resumed a second time.
    let busy = scratch.init("p").resume("job-42").start().unwrap_err();
    assert!(busy.to_string().contains("still being written"), "{busy}");
    third.finish().unwrap();

    let fresh = scratch
        .init("p")
        .id("job-43")
        .resume_if_exists(true)
        .start()
        .unwrap();
    assert_eq!(fresh.log([("loss", 1.0)]), 0);
    fresh.finish().unwrap();
    assert!(matches!(
        scratch.init("p").resume("nope").start(),
        Err(Error::RunNotFound(_))
    ));
    assert!(scratch.init("p").resume_if_exists(true).start().is_err());
    assert!(scratch.init("p").id("../escape").start().is_err());
    assert!(scratch.init("p").config(json!([1, 2])).start().is_err());
}

#[test]
fn artifacts_are_versioned_deduplicated_and_restorable() {
    let scratch = Scratch::new("artifacts");
    let work = scratch.0.join("work");
    fs::create_dir_all(work.join("ckpt/nested")).unwrap();
    let model = work.join("model.bin");
    fs::write(&model, vec![7u8; 100_000]).unwrap();

    let run = scratch.init("p").start().unwrap();
    run.log_at(5, [("loss", 1.0)]);
    let v0 = run
        .log_artifact(&model, ArtifactOptions::named("model").kind("model"))
        .unwrap();
    assert_eq!(
        (v0.version, v0.size, v0.stored, v0.is_dir),
        (0, 100_000, true, false)
    );
    assert_eq!(v0.s, Some(5));
    assert_eq!(v0.files[0].path, "model.bin");
    assert_eq!(v0.files[0].sha256, ounce::hash_file(&model).unwrap().0);

    // Same bytes again: still v0. New bytes: v1.
    let again = run
        .log_artifact(&model, ArtifactOptions::named("model"))
        .unwrap();
    assert_eq!(again.version, 0);
    fs::write(&model, vec![8u8; 50_000]).unwrap();
    let v1 = run
        .log_artifact(
            &model,
            ArtifactOptions::named("model").alias("best").step(9),
        )
        .unwrap();
    assert_eq!((v1.version, v1.s), (1, Some(9)));
    assert_ne!(v1.digest, v0.digest);

    // The default name is the file name; a second name shares stored bytes.
    let copy = run
        .log_artifact(&model, ArtifactOptions::default())
        .unwrap();
    assert_eq!((copy.name.as_str(), copy.version), ("model.bin", 0));

    // A directory, with nesting.
    fs::write(work.join("ckpt/config.json"), b"{}").unwrap();
    fs::write(work.join("ckpt/nested/weights.bin"), vec![1u8; 10]).unwrap();
    let dir_art = run
        .log_artifact(work.join("ckpt"), ArtifactOptions::named("ckpt"))
        .unwrap();
    assert!(dir_art.is_dir);
    let paths: Vec<&str> = dir_art.files.iter().map(|f| f.path.as_str()).collect();
    assert_eq!(paths, ["config.json", "nested/weights.bin"]);

    // Recorded by reference only: nothing is copied.
    let big = work.join("big.bin");
    fs::write(&big, vec![3u8; 1000]).unwrap();
    let reference = run
        .log_artifact(&big, ArtifactOptions::named("big").reference_only())
        .unwrap();
    assert!(!reference.stored);

    // Bad input is refused.
    assert!(
        run.log_artifact(work.join("missing"), ArtifactOptions::default())
            .is_err()
    );
    assert!(
        run.log_artifact(&model, ArtifactOptions::named("a b"))
            .is_err()
    );
    assert!(
        run.log_artifact(&model, ArtifactOptions::named("m").alias("latest"))
            .is_err()
    );
    assert!(
        run.log_artifact(&model, ArtifactOptions::named("m").alias("v3"))
            .is_err()
    );
    fs::create_dir_all(work.join("empty")).unwrap();
    assert!(
        run.log_artifact(work.join("empty"), ArtifactOptions::default())
            .is_err()
    );
    run.finish().unwrap();
    assert!(
        run.log_artifact(&model, ArtifactOptions::default())
            .is_err()
    );

    let store = Store::at(scratch.store());
    let info = only_run(&store);
    let records = info.artifacts().unwrap();
    assert_eq!(records.len(), 5);

    // Three distinct file contents were stored: two models, config, weights = 4.
    let count_objects = || {
        fs::read_dir(store.objects_dir())
            .unwrap()
            .flat_map(|shard| fs::read_dir(shard.unwrap().path()).unwrap())
            .count()
    };
    assert_eq!(count_objects(), 4);

    // Restore each kind and check the bytes.
    let out = scratch.0.join("out");
    fs::create_dir_all(&out).unwrap();
    let v0_record = ounce::select(&records, "model:v0").unwrap();
    let written = ounce::restore(&store, v0_record, &out, false).unwrap();
    assert_eq!(written, [out.join("model.bin")]);
    assert_eq!(fs::read(out.join("model.bin")).unwrap(), vec![7u8; 100_000]);
    // No silent overwrite.
    let best = ounce::select(&records, "model:best").unwrap();
    assert_eq!(best.version, 1);
    assert!(ounce::restore(&store, best, &out, false).is_err());
    ounce::restore(&store, best, &out, true).unwrap();
    assert_eq!(fs::read(out.join("model.bin")).unwrap(), vec![8u8; 50_000]);
    // To an explicit file name.
    ounce::restore(&store, best, &out.join("renamed.bin"), false).unwrap();
    assert_eq!(fs::read(out.join("renamed.bin")).unwrap().len(), 50_000);

    let ckpt = ounce::select(&records, "ckpt").unwrap();
    ounce::restore(&store, ckpt, &out.join("ckpt-copy"), false).unwrap();
    assert_eq!(
        fs::read(out.join("ckpt-copy/nested/weights.bin")).unwrap(),
        vec![1u8; 10]
    );

    // A reference restores from its source while that is unchanged...
    let big_record = ounce::select(&records, "big").unwrap();
    ounce::restore(&store, big_record, &out.join("big.bin"), false).unwrap();
    // ...and refuses once the source no longer matches.
    fs::write(&big, vec![4u8; 1000]).unwrap();
    let changed = ounce::restore(&store, big_record, &out.join("big2.bin"), false).unwrap_err();
    assert!(
        changed.to_string().contains("no longer matches"),
        "{changed}"
    );
    assert!(!out.join("big2.bin").exists());
    fs::remove_file(&big).unwrap();
    let gone = ounce::restore(&store, big_record, &out.join("big3.bin"), false).unwrap_err();
    assert!(gone.to_string().contains("never stored"), "{gone}");

    // Garbage collection keeps what is referenced and what is recent.
    assert_eq!(store.gc(Duration::ZERO).unwrap().objects, 0);
    store.remove(info.id()).unwrap();
    assert!(store.runs().unwrap().is_empty());
    assert_eq!(store.gc(Duration::from_secs(3600)).unwrap().objects, 0);
    let report = store.gc(Duration::ZERO).unwrap();
    assert_eq!(report.objects, 4);
    assert_eq!(report.bytes, 100_000 + 50_000 + 2 + 10);
    assert_eq!(fs::read_dir(store.objects_dir()).unwrap().count(), 0);
}

#[test]
fn artifact_versions_continue_after_a_resume() {
    let scratch = Scratch::new("artresume");
    let file = scratch.0.join("w.bin");
    fs::write(&file, b"one").unwrap();
    let run = scratch.init("p").id("r").start().unwrap();
    run.log_artifact(&file, ArtifactOptions::named("w"))
        .unwrap();
    fs::write(&file, b"two").unwrap();
    run.log_artifact(&file, ArtifactOptions::named("w"))
        .unwrap();
    run.finish().unwrap();

    let run = scratch.init("p").resume("r").start().unwrap();
    // Unchanged since the last version: no new version.
    assert_eq!(
        run.log_artifact(&file, ArtifactOptions::named("w"))
            .unwrap()
            .version,
        1
    );
    fs::write(&file, b"three").unwrap();
    assert_eq!(
        run.log_artifact(&file, ArtifactOptions::named("w"))
            .unwrap()
            .version,
        2
    );
    run.finish().unwrap();
    let versions: Vec<u32> = only_run(run.store())
        .artifacts()
        .unwrap()
        .iter()
        .map(|r| r.version)
        .collect();
    assert_eq!(versions, [0, 1, 2]);
}

#[test]
fn tensor_statistics_round_trip() {
    let scratch = Scratch::new("tensors");
    let run = scratch.init("p").start().unwrap();
    let weights: Vec<f32> = (0..1000).map(|i| (i as f32 - 500.0) / 100.0).collect();
    run.log_at(3, [("loss", 1.0)]);
    run.log_tensor("fc1.weight", "weight", &weights);
    run.log_tensor_stats(
        "fc1.weight",
        "grad",
        vec![10, 100],
        TensorStats::from_f32(&[0.0, f32::NAN, 1.0], 4),
        Some(7),
    );
    run.finish().unwrap();

    let tensors = only_run(run.store()).tensors().unwrap();
    assert_eq!(tensors.len(), 2);
    assert_eq!(
        (
            tensors[0].name.as_str(),
            tensors[0].kind.as_str(),
            tensors[0].s
        ),
        ("fc1.weight", "weight", 3)
    );
    assert_eq!(
        tensors[0].stats,
        TensorStats::from_f32(&weights, ounce::DEFAULT_BINS)
    );
    assert_eq!(tensors[0].shape, [1000]);
    assert_eq!(tensors[0].stats.hist.total(), 1000);
    assert_eq!((tensors[1].s, tensors[1].stats.nan), (7, 1));
    assert_eq!(tensors[1].shape, [10, 100]);
}

#[test]
fn a_write_failure_is_reported_instead_of_hidden() {
    let scratch = Scratch::new("failure");
    let run = scratch
        .init("p")
        .flush_interval(Duration::from_millis(5))
        .start()
        .unwrap();
    run.log([("x", 1.0)]);
    run.flush().unwrap();
    // Pull the directory out from under the writer.
    fs::remove_dir_all(run.dir()).unwrap();
    run.log([("x", 2.0)]);
    let flushed = run.flush();
    assert!(matches!(flushed, Err(Error::Background(_))), "{flushed:?}");
    // Logging stays harmless, and the end of the run says what went wrong.
    run.log([("x", 3.0)]);
    let finished = run.finish();
    assert!(
        matches!(finished, Err(Error::Background(_))),
        "{finished:?}"
    );
}

#[test]
fn runs_are_found_by_friendly_references() {
    let scratch = Scratch::new("pick");
    for (id, name) in [
        ("aaa111", "first"),
        ("aab222", "second"),
        ("bbb333", "second"),
    ] {
        scratch
            .init("p")
            .id(id)
            .name(name)
            .start()
            .unwrap()
            .finish()
            .unwrap();
        std::thread::sleep(Duration::from_millis(5));
    }
    let store = Store::at(scratch.store());
    let runs = store.runs().unwrap();
    let ids: Vec<&str> = runs.iter().map(RunInfo::id).collect();
    assert_eq!(ids, ["bbb333", "aab222", "aaa111"], "newest first");

    let id_of = |reference: &str| pick(&runs, reference).map(|i| runs[i].id().to_owned());
    assert_eq!(id_of("latest").unwrap(), "bbb333");
    assert_eq!(id_of("@").unwrap(), "bbb333");
    assert_eq!(id_of("@0").unwrap(), "bbb333");
    assert_eq!(id_of("@2").unwrap(), "aaa111");
    assert!(matches!(id_of("@3"), Err(Error::RunNotFound(_))));
    assert_eq!(id_of("aab222").unwrap(), "aab222");
    assert_eq!(id_of("first").unwrap(), "aaa111");
    assert_eq!(id_of("b").unwrap(), "bbb333");
    assert_eq!(id_of("aaa").unwrap(), "aaa111");
    assert_eq!(id_of("fir").unwrap(), "aaa111");
    match id_of("second") {
        Err(Error::AmbiguousRun { candidates, .. }) => assert_eq!(candidates.len(), 2),
        other => panic!("expected ambiguity, got {other:?}"),
    }
    assert!(matches!(id_of("aa"), Err(Error::AmbiguousRun { .. })));
    assert!(matches!(id_of("zzz"), Err(Error::RunNotFound(_))));
    assert!(matches!(id_of(""), Err(Error::RunNotFound(_))));

    assert_eq!(store.resolve("first").unwrap().id(), "aaa111");
    assert!(store.run("first").is_err(), "run() takes exact ids only");
    assert!(store.run("../..").is_err());
}

#[test]
fn stores_are_discovered_by_walking_up() {
    let scratch = Scratch::new("discover");
    let project = scratch.0.join("project");
    let deep = project.join("src/models/deep");
    fs::create_dir_all(&deep).unwrap();
    assert_eq!(Store::find_from(&deep), None);

    Store::create(project.join(".ounce")).unwrap();
    let found = Store::find_from(&deep).unwrap();
    assert_eq!(found.root(), project.join(".ounce"));
    assert!(found.runs().unwrap().is_empty());

    let not_a_store = Store::find(Some(&deep)).unwrap_err();
    assert!(
        not_a_store.to_string().contains("not an ounce store"),
        "{not_a_store}"
    );
    assert!(
        Store::find_or_create(Some(&deep.join("custom")))
            .unwrap()
            .exists()
    );
}

#[test]
fn a_detached_handle_does_nothing() {
    let scratch = Scratch::new("detach");
    let run = scratch.init("p").start().unwrap();
    run.log([("x", 1.0)]);
    run.flush().unwrap();
    // What the child of a fork does with its copy of the handle.
    run.detach();
    assert!(!run.is_active());
    run.log([("x", 2.0)]);
    run.finish().unwrap();
    let info = only_run(run.store());
    assert_eq!(
        info.status(),
        Status::Running,
        "the run still belongs to its owner"
    );
    assert_eq!(info.scalars().unwrap().series["x"].values, [1.0]);
}

#[cfg(feature = "system")]
#[test]
fn system_load_is_sampled_in_the_background() {
    let scratch = Scratch::new("system");
    let run = scratch
        .init("p")
        .system_interval(Some(Duration::from_millis(250)))
        .flush_interval(Duration::from_millis(20))
        .start()
        .unwrap();
    run.log_at(4, [("loss", 1.0)]);
    let store = Store::at(scratch.store());
    let deadline = std::time::Instant::now() + Duration::from_secs(20);
    let system = loop {
        let system = only_run(&store).system().unwrap();
        if system.get("cpu").is_some_and(|s| s.len() >= 2) {
            break system;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "no system samples appeared"
        );
        std::thread::sleep(Duration::from_millis(50));
    };
    run.finish().unwrap();

    let cpu = system.get("cpu").unwrap();
    assert!(
        cpu.values.iter().all(|v| (0.0..=100.0).contains(v)),
        "{:?}",
        cpu.values
    );
    assert!(
        cpu.steps.iter().all(|&s| s == 4),
        "samples carry the run's step"
    );
    let mem = system.get("mem").unwrap();
    assert!(mem.values.iter().all(|v| *v > 0.0 && *v <= 100.0));
    assert!(system.get("mem_gb").unwrap().values[0] > 0.0);
    assert!(system.get("proc/rss_gb").unwrap().values[0] > 0.0);
    // System samples never count as training metrics.
    assert_eq!(only_run(&store).summary.metrics.len(), 1);
}

#[cfg(unix)]
#[test]
fn a_forked_child_holds_an_inert_copy() {
    let scratch = Scratch::new("fork");
    let run = scratch
        .init("p")
        .flush_interval(Duration::from_millis(10))
        .start()
        .unwrap();
    run.log([("x", 1.0)]);
    run.flush().unwrap();

    // SAFETY: the child touches only the run handle, which must be inert
    // there, and leaves through `_exit` without unwinding or exit handlers.
    let pid = unsafe { libc::fork() };
    assert!(pid >= 0, "fork failed");
    if pid == 0 {
        let inert = !run.is_active();
        // Far more than the queue holds: a live handle with no writer
        // thread behind it would block here forever.
        for _ in 0..20_000 {
            run.log([("x", 999.0)]);
        }
        run.event(Level::Error, "from the child");
        let harmless = run.finish().is_ok() && run.flush().is_ok();
        unsafe { libc::_exit(if inert && harmless { 0 } else { 1 }) };
    }

    let deadline = std::time::Instant::now() + Duration::from_secs(20);
    let mut status = 0;
    loop {
        let waited = unsafe { libc::waitpid(pid, &mut status, libc::WNOHANG) };
        if waited == pid {
            break;
        }
        assert_eq!(waited, 0, "waitpid failed");
        if std::time::Instant::now() > deadline {
            unsafe { libc::kill(pid, libc::SIGKILL) };
            panic!("the forked child hung");
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(libc::WIFEXITED(status), "child was killed: {status}");
    assert_eq!(libc::WEXITSTATUS(status), 0, "child saw a live handle");

    // The parent's run is exactly as it was, and still usable.
    assert!(run.is_active());
    let info = only_run(run.store());
    assert_eq!(
        info.status(),
        Status::Running,
        "the child's finish() did nothing"
    );
    run.log([("x", 2.0)]);
    run.finish().unwrap();
    let info = only_run(run.store());
    assert_eq!(info.status(), Status::Finished);
    assert_eq!(info.scalars().unwrap().series["x"].values, [1.0, 2.0]);
    assert!(info.events().unwrap().is_empty());
}
