//! The conversation, held between two threads of one process over a pair of
//! pipes: a store "over there" in one directory, its copy in another.

// A helper that panics fails the test that called it, which is what is wanted.
#![allow(clippy::unwrap_used)]

use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use std::{fs, io};

use ounce::{ArtifactOptions, Run, Status, Store};
use serde_json::{Value, json};

use super::*;

struct Fixture {
    dir: PathBuf,
}

impl Fixture {
    fn new(name: &str) -> Self {
        let nanos = std::time::SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "ounce-peer-{name}-{}-{nanos:x}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        Self { dir }
    }

    /// The store on "the other machine".
    fn far(&self) -> PathBuf {
        self.dir.join("far/.ounce")
    }

    /// Its copy here.
    fn near(&self) -> PathBuf {
        self.dir.join("near")
    }

    fn init(&self, name: &str) -> ounce::Init {
        ounce::init("proj")
            .store(self.far())
            .name(name)
            .capture_git(false)
            .system_interval(None)
            .flush_interval(Duration::from_millis(5))
            .command(vec![
                "python".into(),
                "train.py".into(),
                "--api-key=hunter2".into(),
            ])
    }

    fn start(&self, name: &str) -> Run {
        self.init(name).start().unwrap()
    }

    fn share(&self) -> Share {
        Share {
            store: Store::at(self.far()),
            only: None,
            extras: Extras::default(),
            artifacts: false,
            allow_stop: false,
        }
    }

    /// The same file of the same run, over there and here.
    fn pair(&self, id: &str, name: &str) -> (PathBuf, PathBuf) {
        (
            self.far().join("runs").join(id).join(name),
            self.near().join("runs").join(id).join(name),
        )
    }

    fn assert_same(&self, id: &str, name: &str) {
        let (far, near) = self.pair(id, name);
        assert_eq!(
            fs::read(&far).unwrap(),
            fs::read(&near).unwrap(),
            "{name} of {id}"
        );
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

/// Start answering for `share` on another thread, and return the two ends
/// the asking side holds: where replies arrive, and where requests go.
fn answering(share: Share) -> (io::PipeReader, io::PipeWriter) {
    let (requests, ask) = io::pipe().unwrap();
    let (replies, answer) = io::pipe().unwrap();
    std::thread::spawn(move || {
        let _ = serve(&share, requests, answer);
    });
    (replies, ask)
}

fn connect(share: Share) -> Client {
    let (replies, ask) = answering(share);
    Client::over(replies, ask).unwrap()
}

/// Send lines as they are and collect the replies, for requests that an
/// honest `ounce` would never make. None of them may be answered with a file.
fn raw(share: Share, lines: &[&str]) -> Vec<Value> {
    let (replies, mut ask) = answering(share);
    let mut replies = BufReader::new(replies);
    lines
        .iter()
        .map(|line| {
            ask.write_all(line.as_bytes()).unwrap();
            ask.write_all(b"\n").unwrap();
            ask.flush().unwrap();
            let mut reply = String::new();
            replies.read_line(&mut reply).unwrap();
            let reply: Value = serde_json::from_str(&reply).unwrap();
            assert!(
                reply.get("len").is_none(),
                "{line} was answered with a file"
            );
            reply
        })
        .collect()
}

fn names(store: &Path) -> Vec<String> {
    Store::at(store)
        .runs()
        .unwrap()
        .into_iter()
        .map(|run| run.meta.name)
        .collect()
}

#[test]
fn a_copy_follows_the_original() {
    let fixture = Fixture::new("follow");
    let done = fixture.start("done");
    for step in 0..30u64 {
        done.log([("loss", 1.0 / (step as f64 + 1.0))]);
    }
    done.finish().unwrap();
    let live = fixture.start("live");
    live.log([("loss", 0.5)]);
    live.event(ounce::Level::Info, "started");
    live.flush().unwrap();

    let mut client = connect(fixture.share());
    client.sync(&fixture.near(), false).unwrap();
    assert_eq!(names(&fixture.near()), ["live", "done"]);
    for name in ["metrics.jsonl", "summary.json"] {
        fixture.assert_same(done.id(), name);
    }
    fixture.assert_same(live.id(), "events.jsonl");
    let copy = Store::at(fixture.near());
    assert_eq!(copy.resolve("done").unwrap().last_step(), Some(29));
    assert_eq!(copy.resolve("done").unwrap().meta.status, Status::Finished);

    // What is logged over there arrives with the next asking, as the rest
    // of the same files.
    let before = fs::read(fixture.pair(live.id(), "metrics.jsonl").1).unwrap();
    for _ in 0..500 {
        live.log([("loss", 0.25)]);
    }
    live.flush().unwrap();
    client.sync(&fixture.near(), false).unwrap();
    fixture.assert_same(live.id(), "metrics.jsonl");
    let after = fs::read(fixture.pair(live.id(), "metrics.jsonl").1).unwrap();
    assert!(after.len() > before.len() && after.starts_with(&before));
    assert_eq!(copy.resolve("live").unwrap().last_step(), Some(500));

    // Asking again when nothing changed changes nothing.
    client.sync(&fixture.near(), false).unwrap();
    fixture.assert_same(live.id(), "metrics.jsonl");

    live.finish().unwrap();
    client.sync(&fixture.near(), false).unwrap();
    assert_eq!(copy.resolve("live").unwrap().meta.status, Status::Finished);

    // A second asker finds the same copy and has nothing to add to it.
    let mut another = connect(fixture.share());
    another.sync(&fixture.near(), false).unwrap();
    fixture.assert_same(live.id(), "metrics.jsonl");
    fixture.assert_same(done.id(), "metrics.jsonl");
}

#[test]
fn what_was_not_offered_does_not_leave() {
    let fixture = Fixture::new("extras");
    let run = fixture.start("quiet");
    run.log([("loss", 1.0)]);
    run.write_output(false, "the password is hunter2\n");
    run.record_packages("numpy==2.0.0\n");
    run.finish().unwrap();
    let id = run.id().to_owned();
    fs::write(fixture.pair(&id, "code.diff").0, "diff --git a/x b/x\n").unwrap();
    // As a run with saved changes would have it.
    let meta = fixture.pair(&id, "meta.json").0;
    let mut recorded: Value = serde_json::from_slice(&fs::read(&meta).unwrap()).unwrap();
    recorded["git"] = json!({
        "commit": "abc", "dirty": true, "patch": true, "untracked": ["secret.txt"]
    });
    fs::write(&meta, serde_json::to_vec_pretty(&recorded).unwrap()).unwrap();

    connect(fixture.share())
        .sync(&fixture.near(), false)
        .unwrap();
    for held_back in ["output.jsonl", "code.diff", "requirements.txt"] {
        assert!(!fixture.pair(&id, held_back).1.exists(), "{held_back} left");
    }
    let copy = Store::at(fixture.near()).resolve("quiet").unwrap();
    assert!(copy.meta.command.is_empty(), "{:?}", copy.meta.command);
    let git = copy.meta.git.unwrap();
    assert!(!git.patch && git.untracked.is_empty());
    assert_eq!(git.patch_note, "the uncommitted changes were not shared");
    assert_eq!(git.commit, "abc", "what is not private stays");
    // Asked for outright, it is still refused.
    for name in ["output.jsonl", "code.diff", "requirements.txt"] {
        let reply = &raw(fixture.share(), &[&format!(r#"{{"get":"{id}/{name}"}}"#)])[0];
        assert_eq!(reply["error"], format!("{name} is not shared"));
    }

    // Offered, everything arrives exactly as it is.
    let all = Fixture::new("extras-all");
    let mut share = fixture.share();
    share.extras = Extras::ALL;
    connect(share).sync(&all.near(), false).unwrap();
    for name in ["output.jsonl", "code.diff", "requirements.txt", "meta.json"] {
        assert_eq!(
            fs::read(fixture.pair(&id, name).0).unwrap(),
            fs::read(all.near().join("runs").join(&id).join(name)).unwrap(),
            "{name}"
        );
    }
    assert_eq!(Extras::default().left_out().len(), 3);
    assert!(Extras::ALL.left_out().is_empty());
}

#[test]
fn a_line_still_being_written_waits_for_its_end() {
    let fixture = Fixture::new("torn");
    let run = fixture.start("slow");
    run.log([("loss", 1.0)]);
    run.finish().unwrap();
    let (far, near) = fixture.pair(run.id(), "metrics.jsonl");
    let whole = fs::read(&far).unwrap();

    let mut file = OpenOptions::new().append(true).open(&far).unwrap();
    file.write_all(br#"{"s":1,"t":1.5,"m":{"lo"#).unwrap();
    let mut client = connect(fixture.share());
    client.sync(&fixture.near(), false).unwrap();
    assert_eq!(fs::read(&near).unwrap(), whole, "half a line was copied");

    file.write_all(b"ss\":0.5}}\n").unwrap();
    client.sync(&fixture.near(), false).unwrap();
    fixture.assert_same(run.id(), "metrics.jsonl");
    assert!(fs::read(&near).unwrap().len() > whole.len());
}

#[test]
fn a_copy_of_something_else_is_begun_again() {
    let fixture = Fixture::new("replaced");
    let first = fixture.init("first").id("job-17").start().unwrap();
    for step in 0..200u64 {
        first.log([("loss", step as f64)]);
    }
    first.finish().unwrap();
    let mut client = connect(fixture.share());
    client.sync(&fixture.near(), false).unwrap();
    fixture.assert_same("job-17", "metrics.jsonl");

    // Deleted over there, and started again under the id it had.
    Store::at(fixture.far()).remove("job-17").unwrap();
    let second = fixture.init("second").id("job-17").start().unwrap();
    second.log([("accuracy", 0.5)]);
    second.finish().unwrap();
    client.sync(&fixture.near(), false).unwrap();
    assert_eq!(names(&fixture.near()), ["second"]);
    fixture.assert_same("job-17", "metrics.jsonl");
    fixture.assert_same("job-17", "summary.json");

    // The same run, but a copy whose end is not what the original has
    // there: the rest would not belong to it.
    let (far, near) = fixture.pair("job-17", "metrics.jsonl");
    let mut spoiled = fs::read(&near).unwrap();
    let last = spoiled.len() - 2;
    spoiled[last] = b'#';
    fs::write(&near, &spoiled).unwrap();
    let mut file = OpenOptions::new().append(true).open(&far).unwrap();
    file.write_all(b"{\"s\":1,\"t\":2.5,\"m\":{\"accuracy\":0.75}}\n")
        .unwrap();
    client.sync(&fixture.near(), false).unwrap();
    fixture.assert_same("job-17", "metrics.jsonl");

    // And a copy that is longer than the original is not a copy of it.
    let mut longer = fs::read(&far).unwrap();
    longer.extend_from_slice(b"{\"s\":9,\"t\":9.5,\"m\":{\"accuracy\":1}}\n");
    fs::write(&near, &longer).unwrap();
    client.sync(&fixture.near(), false).unwrap();
    fixture.assert_same("job-17", "metrics.jsonl");
}

#[test]
fn only_the_runs_named_are_given_out() {
    let fixture = Fixture::new("only");
    let shown = fixture.start("shown");
    shown.log([("loss", 1.0)]);
    shown.finish().unwrap();
    let hidden = fixture.start("hidden");
    hidden.log([("loss", 2.0)]);
    hidden.finish().unwrap();

    let mut share = fixture.share();
    share.only = Some([shown.id().to_owned()].into());
    let mut client = connect(share.clone());
    client.sync(&fixture.near(), false).unwrap();
    assert_eq!(names(&fixture.near()), ["shown"]);
    // Knowing its id does not help.
    let reply = &raw(
        share,
        &[&format!(r#"{{"get":"{}/meta.json"}}"#, hidden.id())],
    )[0];
    assert_eq!(reply["gone"], true, "{reply}");

    // A run no longer there goes from the copy as well.
    Store::at(fixture.far()).remove(shown.id()).unwrap();
    client.sync(&fixture.near(), false).unwrap();
    assert!(names(&fixture.near()).is_empty());
}

#[test]
fn nothing_outside_the_format_is_read() {
    let fixture = Fixture::new("hostile");
    let run = fixture.start("target");
    run.log([("loss", 1.0)]);
    run.finish().unwrap();
    let id = run.id();
    fs::write(fixture.far().join("runs").join(id).join("stop.json"), "{}").unwrap();
    fs::write(fixture.dir.join("far/secret"), "do not read").unwrap();

    let lines = [
        format!(r#"{{"get":"{id}/../../../secret"}}"#),
        format!(r#"{{"get":"{id}/stop.json"}}"#),
        format!(r#"{{"get":"{id}/"}}"#),
        r#"{"get":"../secret"}"#.to_owned(),
        r#"{"get":"../../secret/meta.json"}"#.to_owned(),
        r#"{"get":"./meta.json"}"#.to_owned(),
        format!(r#"{{"get":"{id}"}}"#),
        r#"{"object":"../../secret","run":"x"}"#.to_owned(),
        format!(r#"{{"object":"{}","run":"{id}"}}"#, "a".repeat(64)),
        format!(r#"{{"stop":"{id}"}}"#),
        "this is not JSON".to_owned(),
        r#"{"something":"new"}"#.to_owned(),
        "[1,2,3]".to_owned(),
        // After all that, an honest question still gets its answer.
        r#"{"list":true}"#.to_owned(),
    ];
    let lines: Vec<&str> = lines.iter().map(String::as_str).collect();
    let replies = raw(fixture.share(), &lines);
    let (last, refused) = replies.split_last().unwrap();
    for (line, reply) in lines.iter().zip(refused) {
        assert!(
            reply.get("error").is_some() || reply["gone"] == true,
            "{line} was answered with {reply}"
        );
    }
    assert_eq!(last["runs"][0]["id"], id);
    let listed: Vec<&str> = last["runs"][0]["files"]
        .as_array()
        .unwrap()
        .iter()
        .map(|file| file["name"].as_str().unwrap())
        .collect();
    assert!(listed.contains(&"metrics.jsonl") && !listed.contains(&"stop.json"));
}

/// An answering side that says whatever the test wants it to.
fn told(replies: &'static [u8]) -> Result<Client> {
    let (requests, ask) = io::pipe().unwrap();
    let (answers, mut answer) = io::pipe().unwrap();
    std::thread::spawn(move || {
        // Wait to be asked, like the real one.
        let mut requests = BufReader::new(requests);
        let mut line = String::new();
        let _ = requests.read_line(&mut line);
        let _ = answer.write_all(replies);
        // It has said all it will say, and stays until the asking side is
        // done.
        drop(answer);
        let _ = requests.read_to_string(&mut line);
    });
    Client::over(answers, ask)
}

#[test]
fn a_stranger_is_not_taken_at_its_word() {
    let fixture = Fixture::new("stranger");
    // Another version, and something that is not ounce at all.
    let newer = told(b"{\"hello\":2}\n").unwrap_err();
    assert!(
        format!("{newer:#}").contains("speaks version 2"),
        "{newer:#}"
    );
    let other = told(b"SSH-2.0-OpenSSH_9.9\n").unwrap_err();
    assert!(format!("{other:#}").contains("did not answer"), "{other:#}");
    assert!(
        told(b"").is_err(),
        "an end that closes without a word is not an ounce"
    );

    // Run names that would leave the copy's directory.
    for id in ["../escape", "a/b", "", ".hidden"] {
        let listing: &'static [u8] = Box::leak(
            format!(
                "{{\"hello\":1}}\n{}\n",
                json!({"runs": [{"id": id, "created": 1.0, "files": []}]})
            )
            .into_bytes()
            .into_boxed_slice(),
        );
        let refused = told(listing)
            .unwrap()
            .sync(&fixture.near(), false)
            .unwrap_err();
        assert!(
            format!("{refused:#}").contains("no run can be called"),
            "{refused:#}"
        );
    }
    assert!(!fixture.dir.join("escape").exists());

    // File names it made up are left alone, the rest is taken.
    let listing: &'static [u8] = Box::leak(
        format!(
            "{{\"hello\":1}}\n{}\n{{\"len\":3,\"from\":0}}\nab\n",
            json!({"runs": [{"id": "fine", "created": 1.0, "files": [
                {"name": "../../escape", "len": 5},
                {"name": "stop.json", "len": 5},
                {"name": "metrics.jsonl", "len": 3},
            ]}]})
        )
        .into_bytes()
        .into_boxed_slice(),
    );
    told(listing).unwrap().sync(&fixture.near(), false).unwrap();
    let copied: Vec<String> = fs::read_dir(fixture.near().join("runs/fine"))
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(copied, ["metrics.jsonl"]);
    assert!(!fixture.dir.join("escape").exists());

    // A reply that promises more than arrives is an error, not a short file
    // taken for a whole one.
    let short: &'static [u8] = Box::leak(
        format!(
            "{{\"hello\":1}}\n{}\n{{\"len\":300,\"from\":0}}\nab\n",
            json!({"runs": [{"id": "cut", "created": 1.0, "files": [
                {"name": "metrics.jsonl", "len": 300},
            ]}]})
        )
        .into_bytes()
        .into_boxed_slice(),
    );
    let (requests, ask) = io::pipe().unwrap();
    let (answers, mut answer) = io::pipe().unwrap();
    std::thread::spawn(move || {
        let _ = answer.write_all(short);
        drop(answer);
        let mut rest = Vec::new();
        let _ = BufReader::new(requests).read_to_end(&mut rest);
    });
    let cut = Client::over(answers, ask)
        .unwrap()
        .sync(&fixture.near(), false)
        .unwrap_err();
    assert!(
        format!("{cut:#}").contains("ended in the middle"),
        "{cut:#}"
    );
}

#[test]
fn artifact_contents_come_when_shared_and_are_checked() {
    let fixture = Fixture::new("objects");
    let weights = fixture.dir.join("weights.bin");
    fs::write(&weights, b"0123456789").unwrap();
    let run = fixture.start("model");
    run.log([("loss", 1.0)]);
    let logged = run
        .log_artifact(&weights, ArtifactOptions::named("model"))
        .unwrap();
    run.finish().unwrap();
    let sha = logged.files[0].sha256.clone();
    let other = fixture.start("other");
    other.log([("loss", 1.0)]);
    other.finish().unwrap();

    // Not offered: the record comes, the contents do not, and asking for
    // them says why.
    let near = Store::at(fixture.near());
    let mut client = connect(fixture.share());
    client.sync(&fixture.near(), false).unwrap();
    assert_eq!(near.resolve("model").unwrap().artifacts().unwrap().len(), 1);
    assert!(!near.object_path(&sha).exists());
    let refused = client.sync(&fixture.near(), true).unwrap_err();
    assert!(
        format!("{refused:#}").contains("ounce share --artifacts"),
        "{refused:#}"
    );

    let mut share = fixture.share();
    share.artifacts = true;
    // A run that does not point at an object does not unlock it.
    let wrong = &raw(
        share.clone(),
        &[&format!(r#"{{"object":"{sha}","run":"{}"}}"#, other.id())],
    )[0];
    assert_eq!(wrong["error"], "that run has no such object");

    // Damaged on the way (here: at the source), it is not kept.
    let original = Store::at(fixture.far()).object_path(&sha);
    fs::write(&original, b"0123456780").unwrap();
    let damaged = connect(share.clone())
        .sync(&fixture.near(), true)
        .unwrap_err();
    assert!(
        format!("{damaged:#}").contains("arrived damaged"),
        "{damaged:#}"
    );
    assert!(!near.object_path(&sha).exists());
    let debris: Vec<_> = fs::read_dir(near.objects_dir()).unwrap().collect();
    assert!(debris.is_empty(), "{debris:?}");

    fs::write(&original, b"0123456789").unwrap();
    connect(share).sync(&fixture.near(), true).unwrap();
    assert_eq!(fs::read(near.object_path(&sha)).unwrap(), b"0123456789");
}

#[test]
fn stopping_needs_to_be_allowed() {
    let fixture = Fixture::new("stop");
    let run = fixture.start("long");
    run.log([("loss", 1.0)]);
    run.flush().unwrap();

    let refused = connect(fixture.share())
        .stop(run.id(), "enough")
        .unwrap_err();
    assert!(
        format!("{refused:#}").contains("ounce share --allow-stop"),
        "{refused:#}"
    );
    assert!(!run.should_stop());

    let mut share = fixture.share();
    share.allow_stop = true;
    let mut client = connect(share);
    client.stop(run.id(), "enough").unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while !run.should_stop() {
        assert!(Instant::now() < deadline, "the request never arrived");
        std::thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(run.stop_reason().as_deref(), Some("enough"));
    run.finish().unwrap();
    let late = client.stop(run.id(), "again").unwrap_err();
    assert!(format!("{late:#}").contains("is not running"), "{late:#}");
}

#[test]
fn silence_is_not_waited_out_for_ever() {
    // The other end is there, and says nothing.
    let (silent, _kept_open) = io::pipe().unwrap();
    let mut patient = Patient::new(silent);
    patient.patience = Duration::from_millis(50);
    let started = Instant::now();
    let error = patient.read(&mut [0u8; 8]).unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::TimedOut);
    assert!(started.elapsed() < Duration::from_secs(5));

    // What does arrive is handed on whole, in order, to the end.
    let (source, mut sink) = io::pipe().unwrap();
    let mut patient = Patient::new(source);
    let sent: Vec<u8> = (0..300_000u32).map(|i| (i % 251) as u8).collect();
    let expected = sent.clone();
    std::thread::spawn(move || sink.write_all(&sent).unwrap());
    let mut received = Vec::new();
    patient.read_to_end(&mut received).unwrap();
    assert_eq!(received, expected);
}

#[test]
fn the_small_parts() {
    // A stamp read back from a file system that keeps less of it.
    let theirs = 1_765_038_000_123_456_789u64;
    for ours in [
        theirs,
        1_765_038_000_123_456_700,
        1_765_038_000_123_456_000,
        1_765_038_000_123_000_000,
        1_765_038_000_000_000_000,
    ] {
        assert!(same_time(ours, theirs), "{ours}");
    }
    assert!(!same_time(theirs + 1, theirs));
    assert!(!same_time(1_765_037_999_000_000_000, theirs));

    assert_ne!(fingerprint(b"abc"), fingerprint(b"abd"));
    assert_eq!(fingerprint(b""), "cbf29ce484222325");
    assert!(is_sha256(&"0f".repeat(32)));
    for odd in ["", "0F", &"0F".repeat(32), &"g".repeat(64), &"0".repeat(63)] {
        assert!(!is_sha256(odd), "{odd:?}");
    }

    // Where the last whole line ends, however long the lines are.
    let dir = Fixture::new("parts");
    let path = dir.dir.join("lines");
    let long = "x".repeat(20_000);
    fs::write(&path, format!("one\n{long}\ntw")).unwrap();
    let mut file = File::open(&path).unwrap();
    let len = file.metadata().unwrap().len();
    assert_eq!(complete(&mut file, 0, len).unwrap(), len - 2);
    assert_eq!(complete(&mut file, 4, len).unwrap(), len - 2);
    assert_eq!(complete(&mut file, len - 2, len).unwrap(), len - 2);
    assert_eq!(complete(&mut file, 0, 3).unwrap(), 0);
    assert_eq!(complete(&mut file, 0, 4).unwrap(), 4);
    assert_eq!(complete(&mut file, 0, 0).unwrap(), 0);

    // Lines within the limit, and beyond it.
    let mut input = BufReader::new(&b"short\nlonger than allowed\n"[..]);
    assert_eq!(read_line(&mut input, 10).unwrap().unwrap(), b"short\n");
    assert!(read_line(&mut input, 10).is_err());
    let mut ended = BufReader::new(&b"no end"[..]);
    assert!(read_line(&mut ended, 100).is_err());
    assert!(
        read_line(&mut BufReader::new(&b""[..]), 100)
            .unwrap()
            .is_none()
    );

    // Only the format's own names, whatever is said to be shared.
    for name in ["stop.json", "mirror.json", "..", "", "meta.json.bak"] {
        assert!(!Extras::ALL.allows(name), "{name:?}");
    }
    assert!(Extras::default().allows("metrics.jsonl"));
    assert!(!Extras::default().allows("output.jsonl"));
}
