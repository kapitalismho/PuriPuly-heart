from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import psutil
from safety import SafetyRefusal, prelaunch, track_for

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REVIEWED = "2c64b3d208b2853f0d0c2142a6253a50b907698d"
SAMPLER = "c451f1b04a940f8d3e297ca58d13eefc338baee8:experiments/gemma4_26b_qat/windows_metrics.py"
PINS = {
    "b11537": "8e2d31e0eb658d0382d3106a61369dff81f0c080",
    "b12774": "171527522610996f5f0acf12334e185156ca8f44",
}
MODELS = {"e4b": "managed_gemma", "gemma26b": "managed_gemma_26b"}


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


class Journal:
    def __init__(self, path: Path, phase: str):
        self.path, self.phase = path, phase

    def __call__(self, kind: str, **data):
        row = {"t": time.perf_counter(), "phase": self.phase, "kind": kind, **data}
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        return row


def isolate(root: Path) -> dict[str, str]:
    keep = {"SYSTEMROOT", "WINDIR", "COMSPEC", "SYSTEMDRIVE", "PATHEXT", "PROCESSOR_ARCHITECTURE", "NUMBER_OF_PROCESSORS", "OS"}
    env = {key: value for key, value in os.environ.items() if key.upper() in keep}
    for name in ("LOCALAPPDATA", "APPDATA", "PROGRAMDATA", "USERPROFILE", "TEMP", "HF_HOME", "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME"):
        directory = root / name.lower()
        directory.mkdir()
        env[name] = str(directory)
    env.update(
        TMP=env["TEMP"], HOME=env["USERPROFILE"],
        PATH=os.pathsep.join([str(Path(sys.executable).parent), str(Path(env["SYSTEMROOT"]) / "System32"), env["SYSTEMROOT"]]),
        PYTHONPATH=str(ROOT / "src"), PYTHONNOUSERSITE="1", PYTHONIOENCODING="utf-8",
        PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
        PURIPULY_HEART_SECRETS_PASSPHRASE=secrets.token_urlsafe(48),
    )
    return env


def configure(command: tuple[str, ...], edits: dict[str, str | None]) -> tuple[str, ...]:
    supported = {
        "--cache-ram": {"0", "512"},
        "--cache-type-k": {"f16", "q8_0"},
        "--cache-type-v": {"f16", "q8_0"},
        "--spec-type": {None},
        "--spec-draft-n-max": {"2", "3"},
        "--spec-draft-n-min": {"1", "2"},
        "--threads": set(map(str, range(1, 7))),
        "--threads-batch": set(map(str, range(1, 13))),
        "--load-mode": {"mmap", "none"},
        "--batch-size": {"256", "512"},
        "--ubatch-size": {"256", "512"},
        "--moe-cache-mib": {"1792", "2132"},
        "--moe-cache-cpu-share": {"0", "0.25"},
        "--n-cpu-moe": {"22"},
    }
    if not isinstance(edits, dict) or any(
        option not in supported or not isinstance(value, (str, type(None))) or value not in supported[option]
        for option, value in edits.items()
    ):
        raise ValueError("experimental options must use bounded screen values")
    argv = list(command)
    for option, value in edits.items():
        if value is None:
            if option != "--spec-type" or option not in argv:
                raise ValueError("only a configured speculation family may be removed")
            index = 1
            while index < len(argv):
                if argv[index] == "--spec-type" or argv[index].startswith("--spec-draft-"):
                    del argv[index:index + 2]
                else:
                    index += 1
        elif option in argv:
            argv[argv.index(option) + 1] = value
        else:
            if option not in {"--cache-ram", "--moe-cache-cpu-share"}:
                raise ValueError("cannot enable a feature absent from the managed profile")
            argv.extend((option, value))
    return tuple(argv)


def listening(port: int) -> bool:
    with socket.socket() as client:
        client.settimeout(0.5)
        return client.connect_ex(("127.0.0.1", port)) == 0

@contextmanager
def owned_scratch(parent):
    path = Path(tempfile.mkdtemp(prefix="app541-", dir=parent))
    try:
        yield path
    finally:
        shutil.rmtree(path)



def controller(args) -> int:
    if os.name != "nt":
        raise RuntimeError("the proof is Windows-only")
    if args.model == "gemma26b" and args.backend != "vulkan":
        raise ValueError("managed Gemma 26B is Vulkan-only")
    evidence = args.out.resolve()
    evidence.parent.mkdir(parents=True, exist_ok=True)
    evidence.touch(exist_ok=False)
    emit = Journal(evidence, "controller")
    try:
        if not re.fullmatch(r"[a-z0-9+_-]+", args.profile):
            raise ValueError("invalid experimental profile name")
        if (not args.edits) != (args.profile == "stock") or (args.build == "b11537" and args.edits):
            raise ValueError("the unchanged reference and tuned profiles must be identified separately")
        if args.profile == "serial":
            raise ValueError("native Vulkan serial admission is not a managed app profile")
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        source_tree = subprocess.check_output(["git", "rev-parse", f"{REVIEWED}:src"], cwd=ROOT, text=True).strip()
        if subprocess.run(["git", "diff", "--quiet", REVIEWED, "--", "src"], cwd=ROOT).returncode or subprocess.check_output(
            ["git", "ls-files", "--others", "--exclude-standard", "--", "src"], cwd=ROOT,
        ):
            raise RuntimeError("the managed experiment requires the exact reviewed app source tree")
        inputs = [HERE / name for name in ("run.py", "host.py", "safety.py")] + [
            HERE.parent / "limits.py", HERE.parent / "native" / "device.py",
        ]
        emit("comparison", app_revision=REVIEWED, app_source_tree=source_tree, checkout_head=head, runtime_build=args.build, runtime_commit=PINS[args.build], model=args.model, requested_backend=args.backend, profile=args.profile, overrides=args.edits, dry=args.dry, runner_hashes={path.name: digest(path) for path in inputs})
        if not args.dry:
            prelaunch(track_for(args.model, args.backend), emit)
        manifest_path = args.manifest.resolve()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["schema_version"] != 1:
            raise ValueError("unsupported asset manifest schema")
        package = manifest["runtimes"][args.build][args.backend]
        exe = Path(package["path"]).resolve()
        if exe.name.casefold() != "llama-server.exe" or digest(exe) != package["sha256"]:
            raise ValueError("runtime executable does not match the handoff pin")
        corpus = args.corpus.resolve()
        emit("artifacts", corpus_sha256=digest(corpus), executable_sha256=package["sha256"], package_members={p.name: digest(p) for p in sorted(exe.parent.iterdir()) if p.is_file() and p.suffix.lower() in {".exe", ".dll"}})
        with owned_scratch(manifest_path.parent) as temp:
            env = isolate(temp)
            if args.backend == "vulkan" and not args.dry:
                if not args.adapter or not re.fullmatch(r"luid_0x[0-9a-f]+_0x[0-9a-f]+_phys_\d+", args.adapter):
                    raise SafetyRefusal("Vulkan proof requires a matched WDDM adapter identifier")
                (temp / "verified_metrics.py").write_bytes(
                    subprocess.check_output(["git", "show", SAMPLER], cwd=ROOT, timeout=15)
                )
            job = {
                "root": str(temp), "evidence": str(evidence), "build": args.build, "backend": args.backend,
                "model": args.model, "profile": args.profile, "edits": args.edits, "executable": package,
                "models": manifest["models"], "corpus": str(corpus), "dry": args.dry,
                "adapter": args.adapter,
            }
            last_instance = None
            for cycle in (range(1) if args.dry else range(2)):
                job["cycle"] = cycle
                with (Path(temp) / "host-console.log").open("wb") as console:
                    host = subprocess.Popen(
                        [sys.executable, str(HERE / "host.py")], stdin=subprocess.PIPE, stdout=console,
                        stderr=subprocess.STDOUT, env=env, cwd=temp,
                    )
                    try:
                        host.communicate(json.dumps(job).encode(), timeout=300)
                    except (TimeoutError, subprocess.TimeoutExpired, KeyboardInterrupt):
                        descendants = psutil.Process(host.pid).children(recursive=True) if host.poll() is None else []
                        for process in reversed(descendants):
                            try:
                                process.kill()
                            except psutil.NoSuchProcess:
                                pass
                        if host.poll() is None:
                            host.kill()
                        host.wait(timeout=15)
                        _, unsettled = psutil.wait_procs(descendants, timeout=5)
                        emit("forced_host_stop", launcher_pid=host.pid, cycle=cycle, unsettled_descendants=[process.pid for process in unsettled])
                        raise
                    finally:
                        rows = [json.loads(line) for line in evidence.read_text(encoding="utf-8").splitlines()]
                        owned = [row for row in rows if row["phase"] == f"cycle-{cycle}" and row["kind"] in ("source_process", "native_spawn", "instance")]
                        def still_alive(row):
                            try:
                                return psutil.Process(row["pid"]).create_time() == row["created"]
                            except psutil.NoSuchProcess:
                                return False
                        remaining = sorted({row["pid"] for row in owned if still_alive(row)})
                        open_ports = [row["port"] for row in owned if "port" in row and listening(row["port"])]
                        emit("reaped", cycle=cycle, launcher_pid=host.pid, host_returncode=host.returncode, live_owned_pids=remaining, accepting_ports=open_ports)
                        if remaining or open_ports:
                            raise RuntimeError("owned-process or loopback-port release was not observed")
                if host.returncode == 3:
                    raise SafetyRefusal("child declined native launch under safety policy")
                if host.returncode:
                    raise RuntimeError(f"source host cycle {cycle} exited {host.returncode}")
                instance = next(row for row in owned if row["kind"] == "instance")["instance"]
                if last_instance == instance:
                    raise RuntimeError("restart did not produce a new application instance")
                last_instance = instance
        emit("outcome", status="preflight_only" if args.dry else "observed")
        return 0
    except SafetyRefusal as exc:
        emit("outcome", status="safety_refused", reason=str(exc))
        return 3
    except Exception as exc:
        emit("outcome", status="failed", error=type(exc).__name__, reason=str(exc) if isinstance(exc, RuntimeError) else None)
        return 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run isolated #541 Windows managed translation proof")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, default=HERE.parent / "native" / "corpus.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--build", choices=PINS, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--backend", choices=("cpu", "vulkan"), required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--edits", type=json.loads, default={})
    parser.add_argument("--adapter", help="matched Vulkan WDDM adapter LUID/physical suffix")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry", action="store_true", help="no model process or translation")
    mode.add_argument("--execute", action="store_true", help="authorized model launch only")
    raise SystemExit(controller(parser.parse_args()))
