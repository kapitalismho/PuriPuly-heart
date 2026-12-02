from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time

import httpx
import psutil

from profiles import BUILDS, DEFAULT_INPUTS, HERE, PRODUCT_PIN, PROFILES, ROOT, TRACKS, args_for, frozen_cases
from puripuly_heart.core.local_translation.runtime import _allocate_loopback_port, _managed_process_environment
from puripuly_heart.core.orchestrator.channel_runtime import ContextEntry
from puripuly_heart.core.orchestrator.context import ContextResolver
from puripuly_heart.providers.llm.messages import build_translation_user_message
from resources import HISTORICAL_SAMPLER, Watchdog, preflight

FLAGS = subprocess.CREATE_NO_WINDOW
ENV = _managed_process_environment()
BACKEND_ENV_PREFIXES = ("LLAMA_", "GGML_", "VK_", "VULKAN_", "MESA_VK_", "RADV_")
PORT_TIMEOUT = httpx.Timeout(120.0, connect=1.0)
COHORT_INPUTS = {"default": DEFAULT_INPUTS, "extended-prompt": HERE / "requests.json"}
RESULTS = HERE / "results"
SERIAL = ("ko-en", "en-ko", "ko-en-short", "en-ko-short", "ko-en-context", "en-ko-context")
PAIRS = (("ko-en-pair", "en-ko-pair"), ("ko-en-short", "en-ko-short"),
         ("ko-en-context", "en-ko-context"))
QUALITY_SEEDS = (3, 11, 23, 37, 59, 83)


class Interrupts:
    def __init__(self):
        self.requested = False
        self.running = False

    def receive(self, _signum, _frame):
        first = not self.requested
        self.requested = True
        if first and self.running:
            raise KeyboardInterrupt

    def check(self):
        if self.requested:
            raise KeyboardInterrupt

    @contextmanager
    def work(self):
        try:
            self.running = True
            self.check()
            yield
        finally:
            self.running = False


def utc():
    return datetime.now(timezone.utc).isoformat()


def file_json(path, obj):
    with path.open("w", encoding="utf-8", newline="\n") as out:
        json.dump(obj, out, ensure_ascii=False, indent=2)
        out.write("\n")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def git(*argv):
    return subprocess.check_output(["git", *argv], cwd=ROOT, text=True, timeout=15).strip()


def validate_assets(manifest, track, build):
    backend, target, spec = TRACKS[track]
    runtime = manifest["runtimes"][build][backend]
    binary = Path(runtime["path"])
    if sha(binary.read_bytes()) != runtime["sha256"]:
        raise RuntimeError("packaged server digest differs from staging manifest")
    model_dir = Path(manifest["models"][target]["path"]).parent
    assets = []
    for asset in spec.assets:
        if asset.filename == spec.draft_filename and track != "cpu":
            continue
        item = manifest["models"]["e4b_draft" if asset.filename == spec.draft_filename else target]
        path = Path(item["path"])
        if (path != model_dir / asset.filename or path.stat().st_size != asset.size_bytes or
                item["sha256"] != asset.sha256):
            raise RuntimeError("model path, size or independently staged hash differs from pin")
        assets.append({"name": asset.filename, "bytes": asset.size_bytes, "sha256": asset.sha256})
    output = subprocess.run([str(binary), "--version"], env=ENV, capture_output=True,
                            text=True, encoding="utf-8", errors="replace", timeout=10,
                            creationflags=FLAGS, cwd=binary.parent)
    text = output.stdout + output.stderr
    identity = re.search(r"\bbuild\s+(\d+),\s+commit\s+([0-9a-f]{9,40})\b", text)
    if (output.returncode or not identity or f"b{identity[1]}" != build or
            not BUILDS[build].startswith(identity[2])):
        raise RuntimeError(f"server identity doesn't match {build}: {text}")
    return binary, model_dir, {"runtime_package": backend, "exe_sha256": runtime["sha256"],
                               "version": text, "commit": BUILDS[build],
                               "model_repo": spec.repo_id, "model_revision": spec.revision,
                               "model_assets": assets}


def sanitize(text, mappings):
    for path, placeholder in mappings:
        if path:
            for spelling in {path, path.replace("\\", "/"), path.replace("\\", "\\\\")}:
                text = re.sub(re.escape(spelling), lambda _: placeholder, text, flags=re.IGNORECASE)
    return text


def make_sanitizer(scratch, binary, model_dir):
    mappings = [(str(scratch), "<owned-run>"), (str(binary.parent), "<runtime-package>"),
                (str(model_dir), "<model-dir>"), (str(ROOT), "<repo>"),
                (os.environ.get("USERPROFILE", ""), "<home>")]
    return lambda text: sanitize(text, mappings)


def clean_record(value, clean):
    if isinstance(value, str):
        return clean(value)
    if isinstance(value, list):
        return [clean_record(item, clean) for item in value]
    if isinstance(value, dict):
        return {key: clean_record(item, clean) for key, item in value.items()}
    return value


def signal_own_console(pid):
    import ctypes as C
    from ctypes import wintypes as W

    kernel = C.WinDLL("kernel32", use_last_error=True)
    kernel.FreeConsole()
    if not kernel.AttachConsole(pid):
        raise C.WinError(C.get_last_error())
    try:
        pids = (W.DWORD * 8)()
        count = kernel.GetConsoleProcessList(pids, len(pids))
        if count != 2 or set(pids[:count]) != {pid, os.getpid()}:
            raise RuntimeError("console is not isolated to owned server and signal helper")
        if not kernel.SetConsoleCtrlHandler(None, True) or not kernel.GenerateConsoleCtrlEvent(0, 0):
            raise C.WinError(C.get_last_error())
        time.sleep(.3)
    finally:
        kernel.FreeConsole()


class Native:
    def __init__(self, run, argv):
        self.run = run
        self.process = None
        self.observer = None
        self.meta = None
        self.sampler_started = False
        self.identities = [None] * 3
        self.lru = [0, 1, 2]
        self.client = httpx.Client(base_url=f"http://127.0.0.1:{argv[argv.index('--port')+1]}",
                                   timeout=PORT_TIMEOUT, trust_env=False)

    def start(self, argv, rawlog):
        startup = None
        if self.run.expert_trace:
            startup = subprocess.STARTUPINFO(dwFlags=subprocess.STARTF_USESHOWWINDOW, wShowWindow=0)
        with rawlog.open("xb") as logs:
            self.started = time.perf_counter()
            self.process = subprocess.Popen(argv, env=ENV, cwd=Path(argv[0]).parent,
                                            stdin=subprocess.DEVNULL, stdout=logs,
                                            stderr=subprocess.STDOUT, startupinfo=startup,
                                            creationflags=subprocess.CREATE_NEW_CONSOLE if startup else FLAGS)
            started_utc = utc()
            self.cycle_record()["started_utc"] = started_utc
        self.observer = Watchdog(self.process, self.run.track, self.run.adapter, self.started)
        self.observer.start()
        self.sampler_started = self.meta["sampler_started"] = True

    def cycle_record(self):
        if self.meta is None:
            self.meta = {"pid": self.process.pid, "started_utc": None, "health": [],
                         "requests": [], "actions": [], "bursts": [], "sampler_started": False}
            self.run.cycles.append(self.meta)
        return self.meta

    def relative(self):
        return time.perf_counter() - self.started

    def ready(self):
        while self.relative() < 120 and self.process.poll() is None:
            before = self.relative()
            try:
                response = self.client.get("/health", timeout=1)
                status = response.status_code
            except httpx.HTTPError as failure:
                status = type(failure).__name__
            self.meta["health"].append({"sent_s": before, "settled_s": self.relative(), "result": status})
            if status == 200:
                self.meta["health_ready_ms"] = self.relative() * 1000
                self.observer.checkpoint()
                self.meta["props"] = self.client.get("/props").raise_for_status().json()
                return
            time.sleep(1)
        self.observer.checkpoint()
        raise TimeoutError("model health did not become ready within 120 seconds")

    def action(self, slot, action, filename, phase):
        start = self.relative()
        response = self.client.post(f"/slots/{slot}?action={action}", json={"filename": filename})
        wall = (self.relative() - start) * 1000
        self.meta["actions"].append({"phase": phase, "slot": slot, "operation": action,
                                     "filename": filename, "status": response.status_code,
                                     "response": response.text, "wall_ms": wall})
        return response

    def completion(self, case, slot, phase, release=None, prefix=False, user_message=None, seed=None):
        expected = self.run.requests["cases"][case]
        sys_prompt = self.run.requests["system_prompts"][expected["prefix"]]
        user = " " if prefix else expected["user_message"] if user_message is None else user_message
        start = self.relative()
        row = {"case": case, "phase": phase, "slot": slot, "start_s": start,
               "prefix_identity": expected["prefix"]}
        if release is not None:
            row["queue_ms"] = max(0, (start - release) * 1000)
        try:
            templated = self.client.post("/apply-template", json={"messages": [
                {"role": "system", "content": sys_prompt}, {"role": "user", "content": user}],
                "add_generation_prompt": True}).raise_for_status().json()["prompt"]
            body = {"prompt": templated, **self.run.requests["completion"], "id_slot": slot}
            if prefix:
                body["n_predict"] = 1
            if seed is not None:
                body["seed"] = seed
            row["body"] = body
            row["completion_sent_s"] = self.relative()
            response = self.client.post("/completion", json=body)
            row["http_status"] = response.status_code
            row["native"] = response.json()
            response.raise_for_status()
            data = row["native"]
            if not data.get("stop") or not isinstance(data.get("content"), str):
                raise RuntimeError("incomplete native terminal response")
            if not prefix and not data["content"].strip():
                raise RuntimeError("empty translation")
        except (Exception, KeyboardInterrupt) as error:
            row["error"] = f"{type(error).__name__}: {error}"
            raise
        finally:
            row["end_s"] = self.relative()
            row["wall_ms"] = (row["end_s"] - start) * 1000
            if "completion_sent_s" in row:
                row["server_wall_ms"] = (row["end_s"] - row["completion_sent_s"]) * 1000
            self.meta["requests"].append(row)

    def ensure(self, case, reserved=()):
        self.observer.checkpoint()
        identity = self.run.requests["cases"][case]["prefix"]
        choices = [s for s in self.lru if s not in reserved]
        slot = next((s for s in choices if self.identities[s] == identity), None)
        if slot is None:
            slot = next((s for s in choices if self.identities[s] is None), choices[0])
            filename = sha(identity.encode())[:16] + ".bin"
            if filename in self.run.checkpoints:
                self.action(slot, "restore", filename, identity).raise_for_status()
            else:
                self.completion(case, slot, "prefix", prefix=True)
                self.observer.checkpoint()
                if self.run.checkpoint_files:
                    self.action(slot, "save", filename, identity).raise_for_status()
                    self.run.checkpoints.add(filename)
            self.identities[slot] = identity
        self.lru.remove(slot)
        self.lru.append(slot)
        return slot

    def serial(self, case, phase):
        self.observer.phase = phase
        self.completion(case, self.ensure(case), phase)
        self.observer.checkpoint()

    def burst(self, pair, phase):
        self.observer.phase = phase
        slots = []
        for case in pair:
            slots.append(self.ensure(case, tuple(slots)))
        release = 0.0
        event = threading.Event()

        def worker(case, slot):
            event.wait()
            self.observer.checkpoint()
            self.completion(case, slot, phase, release=release)
            self.observer.checkpoint()

        capacity = 1 if self.run.track == "cpu" or self.run.profile == "serial" else 2
        with ThreadPoolExecutor(max_workers=capacity) as pool:
            try:
                tasks = [pool.submit(worker, case, slot) for case, slot in zip(pair, slots, strict=True)]
                release = self.relative()
                event.set()
                for result in tasks:
                    result.result()
            except KeyboardInterrupt:
                if self.process.poll() is None:
                    self.process.terminate()
                raise
            finally:
                event.set()
        self.meta["bursts"].append({"phase": phase, "cases": pair, "capacity": capacity,
                                    "release_s": release, "wall_ms": (self.relative() - release) * 1000})

    def close(self):
        process = self.process
        if process is None:
            self.client.close()
            return
        cleanup = "already exited"
        console = {}
        try:
            try:
                if self.observer is not None:
                    self.observer.phase = "shutdown"
                if process.poll() is None and self.sampler_started and self.run.expert_trace:
                    try:
                        result = subprocess.run([sys.executable, __file__, "--signal-owned-console", str(process.pid)],
                                                capture_output=True, text=True, timeout=8, creationflags=FLAGS)
                        console["console_signal"] = {"returncode": result.returncode, "stderr": result.stderr}
                        if not result.returncode:
                            process.wait(timeout=12)
                            cleanup = "graceful owned console Ctrl-C"
                    except subprocess.TimeoutExpired:
                        console["console_signal_timeout"] = True
                    except Exception as error:
                        console["console_signal_error"] = f"{type(error).__name__}: {error}"
            finally:
                if process.poll() is None:
                    process.terminate()
                    cleanup = "Windows TerminateProcess on owned child"
                try:
                    process.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
                    cleanup = "forced after termination timeout"
        finally:
            try:
                if self.observer is not None:
                    self.observer.close()
            finally:
                try:
                    self.client.close()
                finally:
                    self.cycle_record().update(
                        console, retcode=process.returncode, end_s=self.relative(),
                        owned_exit_observed=process.poll() is not None,
                        resource_stop=self.observer.resource_stop if self.observer is not None else None,
                        observer=self.observer.details if self.observer is not None else {"sampler_settled": True},
                        cleanup=cleanup,
                    )


def parse_only(argv, run_dir, clean):
    completed = subprocess.run(argv, env=ENV, cwd=Path(argv[0]).parent,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, encoding="utf-8", errors="replace", timeout=20,
                               creationflags=FLAGS)
    (run_dir / "parse.log").write_text(clean(completed.stdout), encoding="utf-8", newline="\n")
    return {"returncode": completed.returncode,
            "observed_expected_missing_file": (completed.returncode != 0 and
                                               "failed to open GGUF file" in completed.stdout and
                                               "No such file or directory" in completed.stdout),
            "boundary": "exact profile flags and nonexistent owned model; expected missing-file error, never inference"}


def workload(server, scenario, cycle):
    if cycle:
        server.serial("ko-en-short", "restart-restore")
        server.serial("en-ko-short", "restart-restore")
        if server.run.cohort == "default":
            cases = server.run.requests["cases"]
            entry = ContextEntry(cases["ko-en"]["text"], "ko", "en", 0.0, "self")
            context = ContextResolver.render((entry,), "ko")
            user = build_translation_user_message(text=cases["en-ko"]["text"], context=context)
            server.observer.phase = "app-peer-join"
            server.completion("en-ko", server.ensure("en-ko"), "app-peer-join", user_message=user)
            server.observer.checkpoint()
        return
    if scenario == "probe":
        server.serial("ko-en", "first")
        return
    if scenario == "quality-seed":
        server.observer.phase = "quality-seed"
        for seed in QUALITY_SEEDS:
            for case in ("ko-en-short", "en-ko-short"):
                server.completion(case, server.ensure(case), "quality-seed", seed=seed)
                server.observer.checkpoint()
        return
    for case in SERIAL:
        server.serial(case, "serial")
    for i, pair in enumerate(PAIRS):
        server.burst(pair, f"pair-{i}")
    server.burst(("ko-en", "en-ko", "ko-en-short"), "queued-third")
    server.serial("ja-en", "third-identity")
    server.serial("zh-en", "evict-identity")
    server.serial("en-ko", "revisit-identity")
    time.sleep(2)
    server.serial("ko-en", "post-idle")


def emit_arm(label, report, directory=None):
    if directory is not None:
        try:
            file_json(directory / "record.json", report)
        except OSError as error:
            if report["status"] != "interrupted":
                report["status"] = "failed"
            note = f"could not persist arm record: {type(error).__name__}"
            report["error"] = f"{report['error']}; {note}" if "error" in report else note
        else:
            print(label, report["status"], len(report["cycles"]), flush=True)
            return True
    print(json.dumps({"arm": label, **{key: report[key] for key in (
        "track", "build", "profile", "cohort", "scenario", "status", "reason", "error") if key in report}},
        ensure_ascii=False), flush=True)
    return False


def one_run(args, manifest, requests, track, build, profile, label):
    directory = RESULTS / label
    directory_created = False
    interrupts = getattr(args, "interrupts", None) or Interrupts()
    run = argparse.Namespace(track=track, profile=profile, adapter=args.adapter, cycles=[],
                             cohort=args.cohort,
                             checkpoints=set(), requests=requests,
                             checkpoint_files=args.scenario not in {"probe", "quality-seed"},
                             expert_trace=args.expert_trace and track == "26b")
    report = {"track": track, "build": build, "profile": profile, "utc": utc(),
              "cohort": args.cohort, "scenario": args.scenario,
              "revisions": {"product_pin": PRODUCT_PIN, "tool_parent": args.tool_parent,
                            "tool_files_sha256": args.tool_files, "metric_source": HISTORICAL_SAMPLER},
              "requests_sha256": args.requests_sha,
              "observer_version": {"python": sys.version.split()[0], "httpx": httpx.__version__,
                                   "psutil": psutil.__version__},
              "backend_environment_names": sorted(name for name in ENV if name.upper().startswith(BACKEND_ENV_PREFIXES)),
              "cycles": run.cycles}
    clean = lambda text: sanitize(text, [
        (str(args.scratch) if args.scratch is not None else "", "<scratch>"),
        (str(RESULTS), "<results>"), (os.environ.get("USERPROFILE", ""), "<home>")])
    try:
        interrupts.check()
        with tempfile.TemporaryDirectory(prefix="pp541-native-", dir=args.scratch) as raw:
            scratch = Path(raw)
            directory.mkdir(parents=True, exist_ok=False)
            directory_created = True
            binary, model_dir, metadata = validate_assets(manifest, track, build)
            report.update(metadata)
            clean = make_sanitizer(scratch, binary, model_dir)
            if args.scenario == "preflight":
                report["preflight"] = preflight(track, binary, args.device, args.adapter, ENV)
                report["status"] = "veto" if report["preflight"]["blockers"] else "admitted_not_started"
            for cycle in range({"preflight": 0, "full": 2}.get(args.scenario, 1)):
                interrupts.check()
                checkpoint_dir = scratch / "prefix"
                checkpoint_dir.mkdir(exist_ok=True)
                argv = args_for(track, profile, binary=binary,
                                model_dir=scratch / "absent-model-dir" if args.scenario == "parse" else model_dir,
                                port=_allocate_loopback_port(), slot_dir=checkpoint_dir,
                                device=args.device, cores=psutil.cpu_count(logical=False), logical=psutil.cpu_count())
                if run.expert_trace:
                    argv.extend(("--verbosity", "4"))
                if args.scenario == "parse":
                    report["argv"] = [clean(arg) for arg in argv]
                    report["parse"] = parse_only(argv, directory, clean)
                    report["status"] = "parser_observed" if report["parse"]["observed_expected_missing_file"] else "failed"
                    break
                state = preflight(track, binary, args.device, args.adapter, ENV)
                report.setdefault("launches", []).append({"preflight": state, "utc": utc(),
                                                         "argv": [clean(arg) for arg in argv]})
                if state["blockers"]:
                    report["status"] = "veto"
                    break
                interrupts.check()
                run.adapter = state.get("adapter")
                log_path = scratch / f"{cycle}.log"
                server = Native(run, argv)
                try:
                    server.start(argv, log_path)
                    with interrupts.work():
                        server.ready()
                        if cycle == 1:
                            missing = server.action(2, "restore", "intentional-nonexistent.bin", "missing-checkpoint-control")
                            if missing.is_success:
                                raise RuntimeError("missing file unexpectedly restored")
                            server.client.get("/slots").raise_for_status()
                        workload(server, args.scenario, cycle)
                    report["status"] = "completed"
                finally:
                    try:
                        server.close()
                    finally:
                        if server.meta is not None:
                            observations = server.observer.samples if server.observer is not None else ()
                            with (directory / f"{cycle}.samples.jsonl").open("w", encoding="utf-8", newline="\n") as out:
                                out.writelines(json.dumps(sample) + "\n" for sample in observations)
                        if log_path.is_file():
                            (directory / f"{cycle}.native.log").write_text(clean(log_path.read_text(encoding="utf-8", errors="replace")),
                                                                        encoding="utf-8", newline="\n")
                if (server.meta["resource_stop"] or not server.meta["owned_exit_observed"] or
                        not server.meta["observer"]["sampler_settled"]):
                    raise RuntimeError("native process did not complete without a resource or cleanup failure")
    except (Exception, KeyboardInterrupt) as error:
        report["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        report["error"] = clean(f"{type(error).__name__}: {error}" if str(error) else type(error).__name__)
    if interrupts.requested:
        report["status"] = "interrupted"
        report.setdefault("error", "KeyboardInterrupt")
    report = clean_record(report, clean)
    recorded = emit_arm(label, report, directory if directory_created else None)
    return report["status"], recorded


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--adapter")
    parser.add_argument("--device", default="Vulkan0")
    parser.add_argument("--cohort", choices=tuple(COHORT_INPUTS), default="default")
    parser.add_argument("--expert-trace", action="store_true")
    parser.add_argument("--scenario", choices=("preflight", "parse", "probe", "screen", "full", "quality-seed"), required=True)
    parser.add_argument("arm", nargs="+", metavar="TRACK/BUILD/PROFILE/LABEL")
    args = parser.parse_args()
    arms = []
    labels = set()
    for arm in args.arm:
        items = arm.split("/")
        if len(items) != 4:
            parser.error(f"invalid arm: {arm}")
        track, build, profile, label = items
        directory = RESULTS / label
        if (track not in TRACKS or build not in BUILDS or profile not in PROFILES[track] or
                (build == "b11537" and profile != "stock") or not re.fullmatch(r"[a-z0-9-]+", label) or
                label in labels or directory.exists()):
            parser.error(f"invalid or non-fresh arm: {arm}")
        if args.scenario == "quality-seed" and (track, profile, args.cohort) != ("cpu", "stock", "default"):
            parser.error("quality-seed is restricted to shipped-default E4B CPU stock")
        labels.add(label)
        arms.append((track, build, profile, label))
    args.interrupts = Interrupts()
    previous = signal.signal(signal.SIGINT, args.interrupts.receive)
    try:
        return run_arms(args, arms)
    finally:
        signal.signal(signal.SIGINT, previous)


def run_arms(args, arms):
    try:
        data = COHORT_INPUTS[args.cohort].read_bytes()
        cases = json.loads(data)
        if args.cohort == "default" and cases != frozen_cases():
            raise RuntimeError("frozen default model inputs differ from this checkout's managed composition")
        subprocess.run(["git", "diff", "--quiet", PRODUCT_PIN, "--", "src/puripuly_heart"], cwd=ROOT, check=True)
        args.requests_sha = sha(data)
        args.tool_parent = git("rev-parse", "HEAD")
        args.tool_files = {path.name: sha(path.read_bytes()) for path in (
            *(HERE / name for name in ("run.py", "profiles.py", "device.py", "resources.py")), HERE.parent / "limits.py")}
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        if manifest["schema_version"] != 1:
            raise ValueError("unknown staging manifest schema")
        args.interrupts.check()
    except (Exception, KeyboardInterrupt) as error:
        interrupted = isinstance(error, KeyboardInterrupt) or args.interrupts.requested
        first = arms[0][-1]
        for index, (track, build, profile, label) in enumerate(arms):
            report = {"track": track, "build": build, "profile": profile, "cohort": args.cohort,
                      "scenario": args.scenario,
                      "status": "skipped" if index else "interrupted" if interrupted else "failed",
                      "reason": f"not started: invocation setup refused for {first}"}
            if not index:
                report["error"] = sanitize(f"{type(error).__name__}: {error}",
                                           [(str(args.manifest), "<manifest>"),
                                            (os.environ.get("USERPROFILE", ""), "<home>")])
            emit_arm(label, report)
        return 130 if interrupted else 1
    abort = None
    for track, build, profile, label in arms:
        if abort:
            report = {"track": track, "build": build, "profile": profile, "cohort": args.cohort,
                      "scenario": args.scenario, "status": "skipped", "cycles": [],
                      "reason": f"not started: {abort[0]} ended {abort[1]}"}
            directory = None
            if abort[2]:
                directory = RESULTS / label
                try:
                    directory.mkdir(parents=True, exist_ok=False)
                except OSError:
                    directory = None
            emit_arm(label, report, directory)
            continue
        status, recorded = one_run(args, manifest, cases, track, build, profile, label)
        if status in {"failed", "veto", "interrupted"}:
            abort = label, status, recorded
    if args.interrupts.requested or (abort and abort[1] == "interrupted"):
        return 130
    return 2 if abort and abort[1] == "veto" else 1 if abort else 0


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--signal-owned-console":
        signal_own_console(int(sys.argv[2]))
    else:
        raise SystemExit(main())
