from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from host import Proof
from run import HERE, ROOT, SAMPLER, Journal, digest, isolate, owned_scratch
from safety import SafetyRefusal, settle_child


async def verify(package, scratch, env, adapter, emit):
    job = {"root": str(scratch), "dry": False, "backend": "vulkan", "executable": package}
    command = (package["path"], "--device", "Vulkan0")
    high, low = adapter.split("_phys_")[0].rsplit("_", 1)
    wrong = f"{high}_0x{int(low, 16) ^ 1:08x}_phys_0"
    for model in ("e4b", "gemma26b"):
        for expected in (wrong, adapter):
            proof = Proof({**job, "model": model, "adapter": expected}, emit)
            try:
                await proof.gate_device(command, scratch, env)
            except SafetyRefusal as error:
                if expected != wrong or str(error) != "requested WDDM adapter does not match selected Vulkan device":
                    raise
                emit("model_free_refusal", track=proof.track, reason=str(error))
            else:
                if expected == wrong:
                    raise AssertionError("wrong WDDM adapter passed")
                process = await asyncio.create_subprocess_exec(
                    sys._base_executable, "-I", "-c", "print('admitted control child')",
                    cwd=scratch, env=env, stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                try:
                    output, _ = await asyncio.wait_for(process.communicate(), timeout=5)
                finally:
                    await settle_child(process)
                if process.returncode or output.strip() != b"admitted control child":
                    raise AssertionError("admitted control child did not make progress")
                emit("model_free_progress", track=proof.track, returncode=process.returncode,
                     marker=output.decode().strip(), inference=False)
            if proof.children:
                raise AssertionError("device admission probe launched a managed server")


def main(args):
    manifest = args.manifest.resolve()
    data = json.loads(manifest.read_text(encoding="utf-8"))
    if data["schema_version"] != 1 or not re.fullmatch(r"luid_0x[0-9a-f]{8}_0x[0-9a-f]{8}_phys_0", args.adapter):
        raise ValueError("expected the verified handoff and a matched Windows phys_0 LUID")
    package = data["runtimes"]["b12774"]["vulkan"]
    binary = Path(package["path"])
    if binary.name.casefold() != "llama-server.exe" or digest(binary) != package["sha256"]:
        raise ValueError("verified b12774 Vulkan package executable required")
    evidence = args.out.resolve()
    evidence.touch(exist_ok=False)
    emit = Journal(evidence, "model-free")
    checkout = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    sources = [HERE / name for name in ("check_device.py", "host.py", "run.py", "safety.py")] + [
        HERE.parent / "native" / "device.py", HERE.parent / "limits.py",
    ]
    sampler = subprocess.check_output(["git", "show", SAMPLER], cwd=ROOT, timeout=15)
    emit("model_free_identity", checkout_head=checkout, runtime_build="b12774", executable_sha256=package["sha256"],
         sampler=SAMPLER, hashes={path.name: digest(path) for path in sources})
    with owned_scratch(manifest.parent) as scratch:
        env = isolate(scratch)
        (scratch / "verified_metrics.py").write_bytes(sampler)
        os.environ.clear()
        os.environ.update(env)
        asyncio.run(verify(package, scratch, env, args.adapter, emit))
    emit("outcome", status="model_free_device_gate_observed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Model-free #541 Windows GPU admission proof")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--adapter", required=True)
    main(parser.parse_args())
