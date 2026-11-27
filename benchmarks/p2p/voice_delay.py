from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import wave
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import median

import numpy as np
from scipy.signal import resample_poly

from benchmarks.asr.p2p_fixtures import FIXTURE_IDS

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RATE = 48000
PATHS = ("same_pc_proctap", "same_pc_loopback", "device_mic")
LAGS = ("end_lag_ms", "onset_lag_ms", "xcorr_lag_ms")
sys.path.insert(0, str(ROOT / "src"))


def load_clips(data_root):
    manifest = ROOT / "benchmarks/asr/inputs/en.jsonl"
    clean = {r["id"]: r for line in manifest.read_text(encoding="utf-8").splitlines()
             if (r := json.loads(line))["variant"] == "clean"}
    if data_root is None:
        data_root = ROOT / "benchmarks/asr/data"
        if not data_root.is_dir():
            common = subprocess.check_output(
                ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=ROOT, text=True
            ).strip()
            data_root = Path(common).parent / "benchmarks/asr/data"
    clips = {}
    for key in FIXTURE_IDS:
        row = clean[key]
        data = (data_root / row["path"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(f"AMI fixture hash mismatch: {key}")
        with wave.open(io.BytesIO(data), "rb") as stream:
            if (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) != (16000, 1, 2):
                raise ValueError(f"Expected mono PCM16 at 16 kHz: {key}")
            pcm = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2")
        voice = resample_poly(pcm.astype(np.float32) / 32768, 3, 1)
        clips[key] = np.pad(voice, (2 * RATE, 3 * RATE)).clip(-1, 1)
    return clips


def cim(script):
    result = subprocess.check_output(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
         "$ErrorActionPreference='Stop'; [Console]::OutputEncoding=[Text.UTF8Encoding]::new($false); " + script],
        timeout=20,
    )
    return json.loads(result.decode("utf-8-sig"))


def processes():
    import psutil

    clients = []
    puri = 0
    for entry in psutil.process_iter(["name"]):
        name = (entry.info["name"] or "").casefold()
        if name == "puripulyheart.exe":
            puri += 1
        elif name == "vrchat.exe":
            profile, created = "unknown", None
            try:
                proc = psutil.Process(entry.pid)
                created = proc.create_time()
                flags = [arg for arg in proc.cmdline()[1:]
                         if arg == "--profile" or arg.startswith("--profile=")]
                if len(flags) == 1 and flags[0] in ("--profile=0", "--profile=1"):
                    profile = flags[0][-1]
            except psutil.NoSuchProcess:
                continue
            except psutil.AccessDenied:
                pass
            clients.append(dict(pid=entry.pid, profile=profile, created=created))
    return {"clients": clients, "puri": puri}


def targets(state, path):
    clients = state["clients"]
    wanted = ["0"] if path == "device_mic" else ["0", "1"]
    issues = []
    if sorted(c["profile"] for c in clients) != wanted:
        issues.append("Expected exactly these local VRChat profile flags: " + ", ".join(wanted)
                      + ". Missing, unreadable or extra clients cannot be targeted safely.")
    if state["puri"]:
        issues.append("Close the running Puri application before recording.")
    listeners = [c["pid"] for c in clients if c["profile"] == "1"]
    return (listeners[0] if path == "same_pc_proctap" and len(listeners) == 1 else None), issues


def snapshot(args):
    from .voice_delay_audio import inspect_audio

    state = processes()
    pid, problems = targets(state, args.path)
    audio = inspect_audio(args.path, args.device, pid)
    problems.extend(audio["problems"])
    try:
        clips = load_clips(args.data_root)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        clips = {}
        problems.append(f"Public fixture preparation: {exc}")
    return state, clips, {"profiles": state["clients"], "packaged_puri_processes": state["puri"],
                          "verified_public_clips": len(clips), "audio": audio, "problems": problems}


def extra_passes(rows):
    ends = [r["end_lag_ms"] for r in rows if r["stage"] == "stage1" and not r["rejected"]]
    return bool(ends and 80 <= median(ends) <= 200)


def smoke_problem(row):
    reason = row["rejected"]
    if reason not in (None, "ambiguous_correlation_peak"):
        return str(reason)
    match = row.get("clip_match", {})
    if not all((m := match.get(side)) and m["matched"] and not m["issue"]
               for side in ("reference", "listener")):
        return "known clip not established on both routes"
    if not all(v is not None and 0 <= v <= 3000
               for v in (match.get("lag_ms"), *(row[k] for k in LAGS))):
        return "smoke timing outside 0–3 s"
    return None


def results(rows, setup, status):
    scored = [r for r in rows if r["stage"] != "smoke"]
    valid = [r for r in scored if not r["rejected"]]
    text = ["# VRChat voice delay — local run", "", f"Status: {status}. Accepted {len(valid)} of "
            f"{len(scored)} attempted scored trials. Smoke is not scored.", "",
            f"Setup: {json.dumps(setup, ensure_ascii=False)}", "",
            "D is the difference in observed speech end between the cable microphone and the listener capture.",
            "Same-host process capture is not remote mouth-to-ear time. Dedicated loopback includes the render route; "
            "device_mic includes device playout, speaker, air and PC microphone. Internet text, ASR and MT were not timed.", ""]
    if valid:
        text += ["Accepted trials only (ms):", "", "| Metric | Median | Min | Max |", "|---|---:|---:|---:|"]
        for key in LAGS:
            v = [r[key] for r in valid]
            text.append(f"| {key} | {median(v):.1f} | {min(v):.1f} | {max(v):.1f} |")
        d = median(r["end_lag_ms"] for r in valid)
        text += ["", "Estimated direct-original lead, not a measured text race. Positive favors direct. "
                 "Subtract the actual one-way internet text delay from **each** entry:", "",
                 "| Frozen source | Estimated lead at zero text delay (ms) |", "|---|---:|"]
        trace = json.loads((HERE / "draft_trace.json").read_text(encoding="utf-8"))
        for case in trace["cases"]:
            offset = case["arms"]["peer0"][0]["at_ms"] - case["timing"]["self"]["segments"][0]["terminal_ms"]
            text.append(f"| {case['id']} | {offset + d:+.1f} |")
    else:
        text.append("No accepted scored samples. No delay or source lead can be estimated.")
    rejected = Counter(str(r["rejected"]) for r in rows if r["rejected"])
    flags = Counter(flag for r in rows for flag in r["flags"])
    text += ["", f"Rejections, including smoke: {dict(rejected)}. Flags: {dict(flags)}.",
             "Counts are attempts, not independent speakers. Rejections can bias the accepted subset; "
             "one accepted clip is not a typical VRChat delay. See the JSONL for each attempt."]
    return "\n".join(text) + "\n"


def measure(args, state, clips, doctor):
    from .voice_delay_analysis import analyze
    from .voice_delay_audio import capture_trial

    pid, _ = targets(state, args.path)
    hw = cim("@{cpu=@((Get-CimInstance Win32_Processor).Name);gpu=@((Get-CimInstance Win32_VideoController).Name)} | ConvertTo-Json -Compress")
    setup = dict(path=args.path, device=args.device, region=args.region, world=args.world,
                 noise_suppression=args.noise_suppression, **hw)
    base = args.output_root or (Path(tempfile.gettempdir()) / "Puri-voice-delay")
    base.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix=datetime.now().strftime("%Y%m%d-%H%M%S-"), dir=base))
    print(f"Run directory: {folder}", flush=True)
    (folder / "setup.json").write_text(json.dumps(dict(setup=setup, preflight=doctor), indent=2), encoding="utf-8")
    rows = []
    status = "interrupted"
    last_end = None
    with (folder / "voice_delay_trials.jsonl").open("x", encoding="utf-8") as ledger:
        def attempt(stage, key, gap=10):
            nonlocal last_end
            if last_end is not None:
                wait = max(0, last_end + gap - time.monotonic())
                if wait > 30:
                    print(f"Waiting {wait:.0f}s before next pass; Ctrl+C to stop.", flush=True)
                time.sleep(wait)
            row = dict(clip_id=key, trial=len(rows) + 1, stage=stage, path=args.path,
                       started_at=datetime.now().astimezone().isoformat(), rejected=None, flags=[],
                       xcorr_peak_ratio=None, buffers={}, **dict.fromkeys(LAGS))
            print(f"Trial {row['trial']}: {stage}, {key}", flush=True)
            fatal = False
            try:
                current = processes()
                if current["puri"] or sorted(current["clients"], key=lambda c: c["pid"]) != sorted(state["clients"], key=lambda c: c["pid"]):
                    raise RuntimeError("VRChat process identity or Puri state changed; confirm the private setup again")
                ref, peer, stats = capture_trial(
                    args.path, args.device, pid, clips[key], expected_routes=doctor["audio"]["routes"]
                )
                row["buffers"] = stats
                if stats.get("invalid_reason") or stats.get("cleanup_confirmed") is False:
                    raise RuntimeError(stats.get("invalid_reason") or "capture resources did not settle")
                row.update(analyze(ref, peer, clips[key]))
            except Exception as exc:
                row["rejected"] = f"capture/analysis stopped: {type(exc).__name__}: {exc}"
                fatal = True
            except KeyboardInterrupt:
                row["rejected"] = "operator interrupted trial"
                raise
            finally:
                last_end = time.monotonic()
                ledger.write(json.dumps(row, ensure_ascii=True, allow_nan=False) + "\n")
                ledger.flush()
                rows.append(row)
                print(row["rejected"] or f"end lag {row['end_lag_ms']} ms", flush=True)
            if fatal:
                raise RuntimeError(row["rejected"])
            return row

        try:
            smoke = attempt("smoke", FIXTURE_IDS[2])
            if problem := smoke_problem(smoke):
                status = f"smoke failed; no scored trials ({problem})"
                return 1
            for key in (*FIXTURE_IDS, FIXTURE_IDS[0]):
                attempt("stage1", key)
            ends = [r["end_lag_ms"] for r in rows if r["stage"] == "stage1" and not r["rejected"]]
            if extra_passes(rows):
                for _ in range(3):
                    for i, key in enumerate(FIXTURE_IDS):
                        attempt("stage2", key, 300 if i == 0 else 10)
            status = "schedule complete" if ends else "no accepted scored trials"
            if ends and max(ends) - min(ends) > 200:
                status += "; stage-1 end-lag range exceeds 200 ms (review dispersion)"
            return 0 if ends else 1
        except RuntimeError:
            status = "stopped on capture/analysis error; see ledger"
            return 1
        finally:
            report = results(rows, setup, status)
            (folder / "results.md").write_text(report, encoding="utf-8")
            try:
                print(report, flush=True)
            except UnicodeEncodeError:
                print(report.encode("ascii", "replace").decode("ascii"), flush=True)


def main():
    parser = argparse.ArgumentParser(description="Measure only the VRChat voice leg; doctor never records or plays audio.")
    parser.add_argument("action", nargs="?", choices=("doctor", "run"), default="doctor")
    parser.add_argument("--path", choices=PATHS, default=PATHS[0])
    parser.add_argument("--device", type=int, help="Explicit B-only loopback input or physical microphone input index")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--region", default="unknown")
    parser.add_argument("--world", default="unknown", help="Public world name only, not the private instance URL")
    parser.add_argument("--noise-suppression", choices=("on", "off", "unknown"), default="unknown")
    parser.add_argument("--private-ready", action="store_true", help="Owner confirmed isolated Invite room, routing and permission to capture now")
    args = parser.parse_args()
    if os.name != "nt":
        parser.exit(2, "This capture probe requires Windows WASAPI.\n")
    if args.action == "run" and not args.private_ready:
        parser.error("run requires owner confirmation of the private setup and --private-ready; no capture started")
    state, clips, doctor = snapshot(args)
    print(json.dumps(doctor, ensure_ascii=True, indent=2), flush=True)
    if doctor["problems"]:
        return 2
    if args.action == "doctor":
        return 0
    return measure(args, state, clips, doctor)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
