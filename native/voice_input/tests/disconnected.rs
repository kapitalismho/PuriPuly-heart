#[path = "../src/clock.rs"]
mod clock;

use serde_json::{json, Value};
use std::{
    env,
    io::{BufRead, BufReader, Write},
    path::Path,
    process::{Child, Command, Stdio},
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};

struct Owned(Child);

impl Drop for Owned {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[test]
fn unavailable_child_reports_once_and_exits_on_parent_eof() {
    let isolated = env::temp_dir().join(format!("puripuly-absent-openvr-{}", std::process::id()));
    assert!(!isolated.exists());
    let actions = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../src/puripuly_heart/data/voice_input/actions.json");
    let session = "9189db07-edfa-47c3-84c1-0b6ed77556fc";
    let parent_clock = clock::Clock::start().unwrap();
    let before_launch = parent_clock.sample().unwrap().1;
    let mut child = Owned(Command::new(env!("CARGO_BIN_EXE_PuriPulyHeartVoiceInput"))
        .args(["--session", session, "--hand", "right", "--actions"]).arg(actions)
        .env("VR_PATHREG_OVERRIDE", isolated.join("missing.vrpath"))
        .env("VR_OVERRIDE", isolated.join("runtime"))
        .env("VR_CONFIG_PATH", isolated.join("config"))
        .env("VR_LOG_PATH", isolated.join("logs"))
        .stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap());
    let out = child.0.stdout.take().unwrap();
    let (tx, rx) = mpsc::channel();
    let reader = thread::spawn(move || {
        for line in BufReader::new(out).lines() { tx.send(line.unwrap()).unwrap(); }
    });
    let mut prev_ms = 0;
    for (seq, kind) in [(1, "started"), (2, "waiting")] {
        let raw = rx.recv_timeout(Duration::from_secs(5)).unwrap();
        let row: Value = serde_json::from_str(&raw).unwrap();
        let ms = row["ms"].as_u64().unwrap();
        assert!(ms >= prev_ms);
        prev_ms = ms;
        let mut expected = json!({"v": 1, "session": session, "seq": seq, "ms": ms, "epoch": 0, "turn": 0, "kind": kind});
        if kind == "started" {
            let anchor = row["clock_ms"].as_u64().unwrap();
            let at_receipt = parent_clock.sample().unwrap().1;
            assert!((before_launch..=at_receipt).contains(&(anchor - ms)),
                "worker launch is not on the parent clock");
            assert!(anchor <= at_receipt, "started event is from the future");
            expected["clock_ms"] = json!(anchor);
        } else { expected["reason"] = json!("runtime"); }
        assert_eq!(row, expected);
    }
    let stdin = child.0.stdin.as_mut().unwrap();
    stdin.write_all(b"{\"type\":\"haptic\",\"cue\":\"ready\"}\n").unwrap();
    stdin.flush().unwrap();
    assert_eq!(rx.recv_timeout(Duration::from_millis(1150)), Err(mpsc::RecvTimeoutError::Timeout));
    drop(child.0.stdin.take());
    let start = Instant::now();
    loop {
        if let Some(status) = child.0.try_wait().unwrap() { assert!(status.success()); break; }
        assert!(start.elapsed() < Duration::from_secs(3), "child retained a dead parent session");
        thread::sleep(Duration::from_millis(10));
    }
    reader.join().unwrap();
    assert_eq!(rx.try_recv(), Err(mpsc::TryRecvError::Disconnected));
}
