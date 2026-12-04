use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use patchbay::{Device, Lab, LinkCondition, LinkDirection, Nat, Router, RouterPreset};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin};
use tokio::sync::mpsc;
use tokio::time::Instant;

const DHT_PORT: u16 = 49737;
const INFRA: [&str; 5] = ["seed", "dht1", "dht2", "dht3", "dht4"];
const KINDS: [&str; 5] = ["open", "moderate", "strict", "cgnat", "cgnat_sym"];

struct Env {
    node: String,
    script: String,
    prefix: String,
    out: PathBuf,
}

fn now_ms() -> f64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    ts.tv_sec as f64 * 1000.0 + ts.tv_nsec as f64 / 1e6
}

fn access_condition() -> LinkCondition {
    let mut condition = LinkCondition::new();
    condition.latency_ms = 10;
    condition
}

struct Run<'a> {
    env: &'a Env,
    tx: mpsc::UnboundedSender<String>,
    rx: mpsc::UnboundedReceiver<String>,
    out: tokio::fs::File,
    children: HashMap<String, (Child, ChildStdin)>,
    bootstrap: Value,
    infra_ips: Vec<String>,
}

impl<'a> Run<'a> {
    async fn new(env: &'a Env, file: &Path) -> Result<Self> {
        if let Some(parent) = file.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }
        let (tx, rx) = mpsc::unbounded_channel();
        Ok(Self {
            env,
            tx,
            rx,
            out: tokio::fs::File::create(file).await?,
            children: HashMap::new(),
            bootstrap: Value::Null,
            infra_ips: Vec::new(),
        })
    }

    async fn tell(&mut self, name: &str, line: &str) -> Result<()> {
        let (_, stdin) = self.children.get_mut(name).with_context(|| format!("no child {name}"))?;
        stdin.write_all(format!("{line}\n").as_bytes()).await?;
        stdin.flush().await?;
        self.mark("tell", json!({"to": name, "line": line})).await
    }

    fn spawn(&mut self, device: &Device, config: Value) -> Result<()> {
        let name = config["name"].as_str().context("name")?.to_string();
        let mut cmd = tokio::process::Command::new(&self.env.node);
        cmd.arg(&self.env.script)
            .arg(&self.env.prefix)
            .arg(config.to_string())
            .env_remove("NODE_OPTIONS")
            .env_remove("NODE_PATH")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        let mut child = device.spawn_command(cmd)?;
        let stdout = child.stdout.take().context("stdout")?;
        let stderr = child.stderr.take().context("stderr")?;
        let stdin = child.stdin.take().context("stdin")?;
        let tx = self.tx.clone();
        tokio::spawn(async move {
            let mut lines = BufReader::new(stdout).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                let _ = tx.send(line);
            }
        });
        let tx = self.tx.clone();
        let label = name.clone();
        tokio::spawn(async move {
            let mut lines = BufReader::new(stderr).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                let _ = tx.send(json!({"t": now_ms(), "node": label, "ev": "stderr", "line": line}).to_string());
            }
        });
        self.children.insert(name, (child, stdin));
        Ok(())
    }

    async fn mark(&mut self, ev: &str, extra: Value) -> Result<()> {
        let mut row = json!({"t": now_ms(), "node": "lab", "ev": ev});
        if let (Some(row), Some(extra)) = (row.as_object_mut(), extra.as_object()) {
            for (k, v) in extra {
                row.insert(k.clone(), v.clone());
            }
        }
        self.out.write_all(format!("{row}\n").as_bytes()).await?;
        Ok(())
    }

    async fn pump_until(&mut self, deadline: Instant, mut done: impl FnMut(&Value) -> bool) -> Result<bool> {
        loop {
            let line = tokio::select! {
                line = self.rx.recv() => line,
                _ = tokio::time::sleep_until(deadline) => return Ok(false),
            };
            let Some(line) = line else { return Ok(false) };
            self.out.write_all(line.as_bytes()).await?;
            self.out.write_all(b"\n").await?;
            if let Ok(value) = serde_json::from_str::<Value>(&line) {
                if done(&value) {
                    return Ok(true);
                }
            }
        }
    }

    async fn pump_for(&mut self, duration: Duration) -> Result<()> {
        self.pump_until(Instant::now() + duration, |_| false).await?;
        Ok(())
    }

    async fn kill(&mut self, name: &str) -> Result<()> {
        if let Some((mut child, _)) = self.children.remove(name) {
            child.kill().await?;
        }
        Ok(())
    }

    async fn infrastructure(&mut self, lab: &Lab) -> Result<Router> {
        let dc = lab.add_router("dc").build().await?;
        let mut ready = 0;
        for name in INFRA {
            let device = lab.add_device(name).uplink(dc.id()).build().await?;
            let host = device.ip().context("infra ip")?.to_string();
            self.infra_ips.push(host.clone());
            if name == "seed" {
                self.bootstrap = json!([{"host": host, "port": DHT_PORT}]);
            }
            let role = if name == "seed" { "seed" } else { "dht" };
            self.spawn(&device, json!({"name": name, "role": role, "host": host, "port": DHT_PORT, "bootstrap": self.bootstrap}))?;
            let ok = self
                .pump_until(Instant::now() + Duration::from_secs(30), |v| v["ev"] == "ready" && v["node"] == name)
                .await?;
            if !ok {
                bail!("{name} did not become ready");
            }
            ready += 1;
        }
        self.mark("infra_ready", json!({"count": ready})).await?;
        Ok(dc)
    }

    fn peer_config(&self, name: &str, known: &[&str], extra: Value) -> Value {
        let mut config = json!({"name": name, "role": "peer", "bootstrap": self.bootstrap, "known": known, "heartbeatMs": 500});
        if let (Some(config), Some(extra)) = (config.as_object_mut(), extra.as_object()) {
            for (k, v) in extra {
                config.insert(k.clone(), v.clone());
            }
        }
        config
    }
}

async fn access(lab: &Lab, dc: &Router, kind: &str, name: &str) -> Result<Device> {
    let uplink = match kind {
        "public" => dc.id(),
        "open" | "moderate" | "strict" => {
            let nat = match kind {
                "open" => Nat::Open,
                "moderate" => Nat::Moderate,
                _ => Nat::Strict,
            };
            lab.add_router(&format!("r-{name}")).nat(nat).build().await?.id()
        }
        "cgnat" | "cgnat_sym" => {
            let preset = if kind == "cgnat" { RouterPreset::IspCgnat } else { RouterPreset::IspCgnatSymmetric };
            let isp = lab.add_router(&format!("isp-{name}")).preset(preset).build().await?;
            lab.add_router(&format!("r-{name}")).nat(Nat::Moderate).upstream(isp.id()).build().await?.id()
        }
        other => bail!("unknown access kind {other}"),
    };
    let device = lab.add_device(name).uplink(uplink).build().await?;
    device
        .iface("eth0")
        .context("eth0")?
        .set_condition(access_condition(), LinkDirection::Both)
        .await?;
    Ok(device)
}

fn exchanged(seen: &mut HashMap<(String, String), bool>, v: &Value, pairs: &[(&str, &str)]) -> bool {
    if v["ev"] == "rx" {
        if let (Some(node), Some(remote)) = (v["node"].as_str(), v["remote"].as_str()) {
            seen.insert((node.to_string(), remote.to_string()), true);
        }
    }
    pairs.iter().all(|(a, b)| {
        seen.contains_key(&(a.to_string(), b.to_string())) && seen.contains_key(&(b.to_string(), a.to_string()))
    })
}

async fn pair_case(env: &Env, ka: &str, kb: &str, rep: usize, timeout_s: u64) -> Result<bool> {
    let file = env.out.join("matrix").join(format!("{ka}__{kb}__r{rep}.jsonl"));
    let lab = Lab::new().await?;
    let mut run = Run::new(env, &file).await?;
    let dc = run.infrastructure(&lab).await?;
    let a = access(&lab, &dc, ka, "a").await?;
    let b = access(&lab, &dc, kb, "b").await?;
    run.mark("case", json!({"scenario": "matrix", "a": ka, "b": kb, "rep": rep})).await?;
    let known = ["a", "b"];
    run.spawn(&b, run.peer_config("b", &known, json!({})))?;
    run.spawn(&a, run.peer_config("a", &known, json!({"dial": ["b"]})))?;
    run.mark("peers_started", json!({})).await?;
    let mut seen = HashMap::new();
    let ok = run
        .pump_until(Instant::now() + Duration::from_secs(timeout_s), |v| exchanged(&mut seen, v, &[("a", "b")]))
        .await?;
    run.mark("result", json!({"exchanged": ok})).await?;
    if ok {
        run.pump_for(Duration::from_secs(3)).await?;
    }
    run.mark("end", json!({})).await?;
    eprintln!("matrix {ka} x {kb} r{rep}: exchanged={ok}");
    drop(run);
    drop(lab);
    tokio::time::sleep(Duration::from_millis(300)).await;
    Ok(ok)
}

async fn matrix(env: &Env, reps: usize, timeout_s: u64) -> Result<()> {
    for (i, ka) in KINDS.iter().enumerate() {
        for kb in KINDS.iter().skip(i) {
            for rep in 0..reps {
                pair_case(env, ka, kb, rep, timeout_s).await?;
            }
        }
    }
    Ok(())
}

async fn relay(env: &Env, variant: &str) -> Result<()> {
    let relay_cfg = |mode: &str| json!({"relayThrough": "c-relay", "relayMode": mode});
    let none = json!({});
    let (peers, fault_kill): (Vec<(&str, &str, Value)>, &str) = match variant {
        "strict" => (vec![("a", "strict", relay_cfg("auto")), ("b", "strict", relay_cfg("auto")), ("c", "moderate", json!({"relayServer": "c-relay"}))], "c"),
        "cgnat_sym" => (vec![("a", "cgnat_sym", relay_cfg("auto")), ("b", "cgnat_sym", relay_cfg("auto")), ("c", "moderate", json!({"relayServer": "c-relay"}))], "c"),
        "control" => (vec![("a", "strict", none.clone()), ("b", "strict", none.clone()), ("c", "moderate", none.clone())], "c"),
        "open_relay" => (vec![("a", "strict", relay_cfg("force")), ("b", "strict", relay_cfg("force")), ("c", "open", json!({"relayServer": "c-relay"}))], "c"),
        "forward_open" => (vec![
            ("a", "strict", json!({"forwardTo": ["b"], "forwardVia": ["c", "d"]})),
            ("b", "strict", json!({"forwardTo": ["a"], "forwardVia": ["c", "d"]})),
            ("c", "moderate", none.clone()),
            ("d", "open", none.clone()),
        ], "c"),
        "forward" => (vec![
            ("a", "strict", json!({"forwardTo": ["b"], "forwardVia": ["c", "d"]})),
            ("b", "strict", json!({"forwardTo": ["a"], "forwardVia": ["c", "d"]})),
            ("c", "moderate", none.clone()),
            ("d", "moderate", none.clone()),
        ], "c"),
        other => bail!("unknown relay variant {other}"),
    };
    let file = env.out.join("relay").join(format!("{variant}.jsonl"));
    let lab = Lab::new().await?;
    let mut run = Run::new(env, &file).await?;
    let dc = run.infrastructure(&lab).await?;
    let names: Vec<&str> = peers.iter().map(|p| p.0).collect();
    let mut known: Vec<&str> = names.clone();
    known.push("c-relay");
    let mut devices = Vec::new();
    for (name, kind, _) in &peers {
        devices.push(access(&lab, &dc, kind, name).await?);
    }
    let kinds: serde_json::Map<String, Value> = peers.iter().map(|(n, k, _)| (n.to_string(), json!(k))).collect();
    run.mark("case", json!({"scenario": "relay", "variant": variant, "kinds": kinds})).await?;
    for (index, (name, _, extra)) in peers.iter().enumerate().rev() {
        let dial: Vec<&str> = names.iter().skip(index + 1).copied().collect();
        let config = run.peer_config(name, &known, merge(extra, json!({"dial": dial})));
        run.spawn(&devices[index], config)?;
    }
    run.mark("peers_started", json!({})).await?;
    let mut pairs = Vec::new();
    for (i, x) in names.iter().enumerate() {
        for y in names.iter().skip(i + 1) {
            pairs.push((*x, *y));
        }
    }
    let target: Vec<(&str, &str)> = if variant.starts_with("forward") { pairs.iter().copied().filter(|p| *p != ("a", "b")).collect() } else { pairs.clone() };
    let mut seen = HashMap::new();
    let ok = run
        .pump_until(Instant::now() + Duration::from_secs(240), |v| exchanged(&mut seen, v, &target))
        .await?;
    run.mark("result", json!({"target_pairs_exchanged": ok})).await?;
    run.pump_for(Duration::from_secs(30)).await?;
    run.mark("fault", json!({"what": format!("kill {fault_kill}")})).await?;
    run.kill(fault_kill).await?;
    run.mark("killed", json!({"what": fault_kill})).await?;
    run.pump_for(Duration::from_secs(40)).await?;
    run.mark("end", json!({})).await?;
    eprintln!("relay {variant}: target_pairs_exchanged={ok}");
    Ok(())
}

fn merge(a: &Value, b: Value) -> Value {
    let mut out = a.clone();
    if let (Some(out), Some(b)) = (out.as_object_mut(), b.as_object()) {
        for (k, v) in b {
            out.insert(k.clone(), v.clone());
        }
    }
    out
}

async fn heartbeat(env: &Env, phase_s: u64) -> Result<()> {
    let file = env.out.join("heartbeat").join("run.jsonl");
    let lab = Lab::new().await?;
    let mut run = Run::new(env, &file).await?;
    let dc = run.infrastructure(&lab).await?;
    let a = access(&lab, &dc, "moderate", "a").await?;
    let b = access(&lab, &dc, "moderate", "b").await?;
    let spare = lab.add_router("r-spare").nat(Nat::Moderate).build().await?;
    run.mark("case", json!({"scenario": "heartbeat", "a": "moderate", "b": "moderate"})).await?;
    let known = ["a", "b"];
    run.spawn(&b, run.peer_config("b", &known, json!({})))?;
    run.spawn(&a, run.peer_config("a", &known, json!({"dial": ["b"]})))?;
    let mut seen = HashMap::new();
    let ok = run
        .pump_until(Instant::now() + Duration::from_secs(60), |v| exchanged(&mut seen, v, &[("a", "b")]))
        .await?;
    run.mark("result", json!({"exchanged": ok})).await?;
    if !ok {
        bail!("heartbeat pair did not connect");
    }
    let presets: [(&str, LinkCondition); 5] = [
        ("base", access_condition()),
        ("wifi", LinkCondition::wifi()),
        ("wifi_bad", LinkCondition::wifi_bad()),
        ("mobile_4g", LinkCondition::mobile_4g()),
        ("mobile_3g", LinkCondition::mobile_3g()),
    ];
    for (label, condition) in presets {
        for device in [&a, &b] {
            device.iface("eth0").context("eth0")?.set_condition(condition, LinkDirection::Both).await?;
        }
        run.mark("phase", json!({"condition": label, "seconds": phase_s})).await?;
        run.pump_for(Duration::from_secs(phase_s)).await?;
    }
    for device in [&a, &b] {
        device.iface("eth0").context("eth0")?.set_condition(access_condition(), LinkDirection::Both).await?;
    }
    for outage_s in [3u64, 10, 30] {
        run.mark("phase", json!({"condition": "steady"})).await?;
        run.pump_for(Duration::from_secs(10)).await?;
        run.mark("fault", json!({"what": "b link_down", "seconds": outage_s})).await?;
        b.iface("eth0").context("eth0")?.link_down().await?;
        run.pump_for(Duration::from_secs(outage_s)).await?;
        b.iface("eth0").context("eth0")?.link_up().await?;
        run.mark("fault", json!({"what": "b link_up"})).await?;
        run.pump_for(Duration::from_secs(45)).await?;
    }
    run.mark("fault", json!({"what": "b replug to another NAT"})).await?;
    b.iface("eth0").context("eth0")?.replug(spare.id()).await?;
    run.pump_for(Duration::from_secs(60)).await?;
    run.mark("end", json!({})).await?;
    eprintln!("heartbeat done");
    Ok(())
}

async fn recovery(env: &Env, kick_ms: u64) -> Result<()> {
    let file = env.out.join("recovery").join(format!("kick{kick_ms}.jsonl"));
    let lab = Lab::new().await?;
    let mut run = Run::new(env, &file).await?;
    let dc = run.infrastructure(&lab).await?;
    let a = access(&lab, &dc, "moderate", "a").await?;
    let b = access(&lab, &dc, "moderate", "b").await?;
    let spare = lab.add_router("r-spare").nat(Nat::Moderate).build().await?;
    run.mark("case", json!({"scenario": "recovery", "kickAfterMs": kick_ms})).await?;
    let known = ["a", "b"];
    let extra = if kick_ms > 0 { json!({"kickAfterMs": kick_ms}) } else { json!({}) };
    run.spawn(&b, run.peer_config("b", &known, extra.clone()))?;
    run.spawn(&a, run.peer_config("a", &known, merge(&extra, json!({"dial": ["b"]}))))?;
    let mut seen = HashMap::new();
    let ok = run
        .pump_until(Instant::now() + Duration::from_secs(60), |v| exchanged(&mut seen, v, &[("a", "b")]))
        .await?;
    if !ok {
        bail!("recovery pair did not connect");
    }
    for outage_s in [10u64, 30] {
        run.mark("phase", json!({"condition": "steady"})).await?;
        run.pump_for(Duration::from_secs(10)).await?;
        run.mark("fault", json!({"what": "b link_down", "seconds": outage_s})).await?;
        b.iface("eth0").context("eth0")?.link_down().await?;
        run.pump_for(Duration::from_secs(outage_s)).await?;
        b.iface("eth0").context("eth0")?.link_up().await?;
        run.mark("fault", json!({"what": "b link_up"})).await?;
        run.pump_for(Duration::from_secs(50)).await?;
    }
    run.mark("fault", json!({"what": "b replug to another NAT"})).await?;
    b.iface("eth0").context("eth0")?.replug(spare.id()).await?;
    run.pump_for(Duration::from_secs(50)).await?;
    run.mark("end", json!({})).await?;
    eprintln!("recovery kick{kick_ms} done");
    Ok(())
}

async fn nft(device: &Device, script: &str) -> Result<String> {
    let mut cmd = tokio::process::Command::new("nft");
    cmd.arg("-f").arg("-").stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = device.spawn_command(cmd)?;
    let mut stdin = child.stdin.take().context("nft stdin")?;
    stdin.write_all(script.as_bytes()).await?;
    drop(stdin);
    let output = child.wait_with_output().await?;
    if !output.status.success() {
        bail!("nft failed: {}", String::from_utf8_lossy(&output.stderr));
    }
    Ok(String::from_utf8_lossy(&output.stdout).to_string())
}

async fn outsider(env: &Env, variant: &str) -> Result<()> {
    let file = env.out.join("outsider").join(format!("{variant}.jsonl"));
    let lab = Lab::new().await?;
    let mut run = Run::new(env, &file).await?;
    let dc = run.infrastructure(&lab).await?;
    let a = access(&lab, &dc, "moderate", "a").await?;
    let b = access(&lab, &dc, "moderate", "b").await?;
    let o = access(&lab, &dc, "moderate", "o").await?;
    run.mark("case", json!({"scenario": "outsider", "variant": variant})).await?;
    let known = ["a", "b", "o"];
    let mut member = json!({"topic": "instance-1"});
    match variant {
        "open" => {}
        "allowlist" => member["allow"] = json!(["a", "b"]),
        other => bail!("unknown outsider variant {other}"),
    }
    run.spawn(&b, run.peer_config("b", &known, member.clone()))?;
    run.spawn(&a, run.peer_config("a", &known, member))?;
    let mut seen = HashMap::new();
    let mut wan: HashMap<String, String> = HashMap::new();
    let ok = run
        .pump_until(Instant::now() + Duration::from_secs(60), |v| {
            if v["ev"] == "ready" {
                if let (Some(n), Some(h)) = (v["node"].as_str(), v["host"].as_str()) {
                    wan.insert(n.to_string(), h.to_string());
                }
            }
            exchanged(&mut seen, v, &[("a", "b")])
        })
        .await?;
    run.mark("members_exchanged", json!({"ok": ok, "wan": wan})).await?;
    if !ok {
        bail!("members did not connect over the topic");
    }
    let mut script = String::from("add table inet watch\nadd chain inet watch in { type filter hook input priority 0; policy accept; }\n");
    for n in ["a", "b"] {
        let host = wan.get(n).with_context(|| format!("no public address for {n}"))?;
        script += &format!("add rule inet watch in ip saddr {host} counter comment \"from-{n}\"\n");
    }
    nft(&o, &script).await?;
    run.spawn(&o, json!({"name": "o", "role": "outsider", "bootstrap": run.bootstrap, "known": known, "lookupTopic": "instance-1", "heartbeatMs": 500}))?;
    run.mark("outsider_started", json!({})).await?;
    run.pump_for(Duration::from_secs(45)).await?;
    let listing = nft(&o, "list table inet watch\n").await?;
    run.mark("counters", json!({"nft": listing})).await?;
    run.mark("end", json!({})).await?;
    eprintln!("outsider {variant} done");
    Ok(())
}

async fn rotation(env: &Env, policy: &str, skew: &str, rep: usize) -> Result<()> {
    let steps: Vec<(Vec<&str>, u64)> = match skew {
        "none" => vec![(vec!["a", "b", "c"], 0)],
        "newcomer_late" => vec![(vec!["a", "b"], 0), (vec!["c"], 2000)],
        "member_late" => vec![(vec!["a", "c"], 0), (vec!["b"], 2000)],
        other => bail!("unknown skew {other}"),
    };
    if policy != "instance" && policy != "roster" {
        bail!("unknown policy {policy}");
    }
    let file = env.out.join("rotation").join(format!("{policy}__{skew}__r{rep}.jsonl"));
    let lab = Lab::new().await?;
    let mut run = Run::new(env, &file).await?;
    let dc = run.infrastructure(&lab).await?;
    let a = access(&lab, &dc, "moderate", "a").await?;
    let b = access(&lab, &dc, "moderate", "b").await?;
    let c = access(&lab, &dc, "moderate", "c").await?;
    run.mark("case", json!({"scenario": "rotation", "policy": policy, "skew": skew, "rep": rep})).await?;
    let known = ["a", "b", "c"];
    let base = json!({"policy": policy, "instance": "instance-1"});
    run.spawn(&b, run.peer_config("b", &known, merge(&base, json!({"roster": ["a", "b"]}))))?;
    run.spawn(&a, run.peer_config("a", &known, merge(&base, json!({"roster": ["a", "b"]}))))?;
    let mut seen = HashMap::new();
    let ok = run
        .pump_until(Instant::now() + Duration::from_secs(60), |v| exchanged(&mut seen, v, &[("a", "b")]))
        .await?;
    if !ok {
        bail!("a and b did not connect");
    }
    run.spawn(&c, run.peer_config("c", &known, base.clone()))?;
    let ready = run
        .pump_until(Instant::now() + Duration::from_secs(30), |v| v["ev"] == "ready" && v["node"] == "c")
        .await?;
    if !ready {
        bail!("c did not bootstrap");
    }
    run.pump_for(Duration::from_secs(5)).await?;
    let dht_set = run.infra_ips.join(", ");
    for device in [&a, &b, &c] {
        nft(
            device,
            &format!(
                "add table inet watch\nadd chain inet watch out {{ type filter hook output priority 0; policy accept; }}\nadd rule inet watch out ip daddr {{ {dht_set} }} counter comment \"to-dht\"\n"
            ),
        )
        .await?;
    }
    run.mark("join_event", json!({})).await?;
    let started = Instant::now();
    let mut seen = HashMap::new();
    let pairs = [("a", "c"), ("b", "c")];
    let mut done = false;
    for (names, delay) in &steps {
        if *delay > 0 && !done {
            done = run
                .pump_until(started + Duration::from_millis(*delay), |v| exchanged(&mut seen, v, &pairs))
                .await?;
        }
        for name in names {
            run.tell(name, "roster a,b,c").await?;
        }
    }
    if !done {
        done = run
            .pump_until(started + Duration::from_secs(60), |v| exchanged(&mut seen, v, &pairs))
            .await?;
    }
    run.mark("joined", json!({"ok": done})).await?;
    let settle = started + Duration::from_secs(30);
    if Instant::now() < settle {
        run.pump_until(settle, |_| false).await?;
    }
    run.mark("leave_event", json!({})).await?;
    run.kill("c").await?;
    run.tell("a", "roster a,b").await?;
    run.tell("b", "roster a,b").await?;
    run.pump_for(Duration::from_secs(20)).await?;
    let mut listing = serde_json::Map::new();
    for (name, device) in [("a", &a), ("b", &b), ("c", &c)] {
        listing.insert(name.to_string(), json!(nft(device, "list table inet watch\n").await?));
    }
    run.mark("counters", json!({"nft": listing})).await?;
    run.mark("end", json!({})).await?;
    eprintln!("rotation {policy} {skew}: joined={done}");
    Ok(())
}

fn main() -> Result<()> {
    patchbay::init_userns().expect("failed to enter user namespace");
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 6 {
        bail!("Usage: puri-netlab <node> <netpeer.cjs> <npm prefix> <outdir> <scenario> [args]");
    }
    let env = Env {
        node: args[1].clone(),
        script: args[2].clone(),
        prefix: args[3].clone(),
        out: PathBuf::from(&args[4]),
    };
    let scenario = args[5].clone();
    let rest: Vec<String> = args[6..].to_vec();
    tokio::runtime::Builder::new_multi_thread().enable_all().build()?.block_on(async move {
        match scenario.as_str() {
            "matrix" => {
                let reps = rest.first().map(|s| s.parse()).transpose()?.unwrap_or(2);
                let timeout = rest.get(1).map(|s| s.parse()).transpose()?.unwrap_or(45);
                matrix(&env, reps, timeout).await
            }
            "pair" => {
                let rep = rest.get(2).map(|s| s.parse()).transpose()?.unwrap_or(0);
                pair_case(&env, &rest[0], &rest[1], rep, 45).await.map(|_| ())
            }
            "relay" => relay(&env, rest.first().map(String::as_str).unwrap_or("strict")).await,
            "recovery" => recovery(&env, rest.first().map(|s| s.parse()).transpose()?.unwrap_or(0)).await,
            "heartbeat" => heartbeat(&env, rest.first().map(|s| s.parse()).transpose()?.unwrap_or(120)).await,
            "outsider" => outsider(&env, rest.first().map(String::as_str).unwrap_or("open")).await,
            "rotation" => {
                let rep = rest.get(2).map(|s| s.parse()).transpose()?.unwrap_or(0);
                rotation(&env, rest.first().map(String::as_str).unwrap_or("roster"), rest.get(1).map(String::as_str).unwrap_or("none"), rep)
                    .await
            }
            other => bail!("unknown scenario {other}"),
        }
    })
}
