from __future__ import annotations

import asyncio
import ctypes as C
import os
import socket
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import psutil

import safety
from host import isolate_network
from limits import SUSTAINED_AVAILABLE_BYTES, SUSTAINED_COMMIT_BYTES
from run import owned_scratch


class SafetyChecks(unittest.TestCase):
    def test_native_admission_boundaries(self):
        for track in ("cpu", "vulkan", "26b"):
            ram, commit, gpu = safety.admission_limits(track)
            with self.subTest(track=track), patch.object(safety.psutil, "process_iter", return_value=[]):
                for available, headroom in ((ram - 1, commit), (ram, commit - 1), (ram, commit)):
                    rows = []
                    with patch.object(safety, "memory", return_value={"ram": available, "commit_headroom": headroom}):
                        report = lambda kind, **fields: rows.append(fields)
                        if available < ram or headroom < commit:
                            with self.assertRaises(safety.SafetyRefusal):
                                safety.prelaunch(track, report)
                        else:
                            safety.prelaunch(track, report)
                    self.assertEqual(rows[0]["required_gpu_headroom_bytes"], gpu)

    def test_selected_vulkan_budget_and_identity_refusals(self):
        report = lambda *args, **kwargs: None
        adapters = [("Requested GPU", "matched"), ("Other GPU", "not-matched")]
        for track in ("vulkan", "26b"):
            with self.subTest(track=track):
                required = safety.admission_limits(track)[2]
                enough_mib = (required + safety.MIB - 1) // safety.MIB
                probe = f"Vulkan0: Other GPU (32768 MiB, 32768 MiB free)\n  Vulkan1: Requested GPU (16384 MiB, {enough_mib} MiB free)\n"
                usage = 16384 * safety.MIB - required
                safety.selected_device_budget(probe, "Vulkan1", "matched", adapters, usage, track, report)
                for selected, adapter, identities, used, listed in (
                    ("Vulkan0", "matched", adapters, usage, probe),
                    ("Vulkan1", "matched", [*adapters, ("Requested GPU", "duplicate")], usage, probe),
                    ("Vulkan1", "matched", adapters, None, probe),
                    ("Vulkan1", "matched", adapters, usage + 1, probe),
                    ("Vulkan1", "matched", adapters, usage, probe.replace(f"{enough_mib} MiB free", f"{enough_mib - 1} MiB free")),
                ):
                    with self.assertRaises(safety.SafetyRefusal):
                        safety.selected_device_budget(listed, selected, adapter, identities, used, track, report)

    def test_readonly_weight_or_manifest_never_staged(self):
        with tempfile.TemporaryDirectory() as temporary:
            shared = Path(temporary)
            volume = C.create_unicode_buffer(32)
            self.assertTrue(C.windll.kernel32.GetVolumeInformationW(shared.anchor, None, 0, None, None, None, volume, len(volume)))
            self.assertEqual(volume.value, "NTFS")
            first, second, manifest = (shared / name for name in ("model.gguf", "draft.gguf", "manifest.json"))
            originals = (first, second, manifest)
            for path in originals:
                path.write_text(path.name, encoding="ascii")
            for rejected in originals:
                with self.subTest(asset=rejected.name):
                    rejected.chmod(stat.S_IREAD)
                    before = [(p.read_bytes(), p.stat().st_file_attributes, p.stat().st_nlink) for p in originals]
                    with self.assertRaises(safety.SafetyRefusal), owned_scratch(shared) as trial:
                        destination = trial / "models"
                        try:
                            safety.stage_model_files((first, second), manifest, destination, False)
                        finally:
                            self.assertFalse(destination.exists())
                    after = [(p.read_bytes(), p.stat().st_file_attributes, p.stat().st_nlink) for p in originals]
                    self.assertEqual(before, after)
                    rejected.chmod(stat.S_IWRITE)
            with owned_scratch(shared) as trial:
                destination = trial / "models"
                safety.stage_model_files((first, second), manifest, destination, False)
                self.assertTrue((destination / first.name).samefile(first))
                self.assertFalse((destination / "installed-manifest.json").samefile(manifest))
                safety.stage_model_files((first, second), manifest, destination, True)
            self.assertEqual([path.stat().st_nlink for path in originals], [1, 1, 1])

    def test_cleanup_never_clears_shared_attributes(self):
        with tempfile.TemporaryDirectory() as temporary:
            shared = Path(temporary)
            weight = shared / "model.gguf"
            weight.write_bytes(b"owned synthetic weight")
            try:
                try:
                    with owned_scratch(shared) as trial:
                        os.link(weight, trial / weight.name)
                        weight.chmod(stat.S_IREAD)
                except PermissionError:
                    self.assertTrue((trial / weight.name).samefile(weight))
                self.assertTrue(weight.stat().st_file_attributes & stat.FILE_ATTRIBUTE_READONLY)
                self.assertEqual(weight.read_bytes(), b"owned synthetic weight")
            finally:
                weight.chmod(stat.S_IWRITE)

    def test_only_claimed_python_socket_paths_intercepted(self):
        hits = []
        native = lambda *args, **kwargs: "delegate"
        with (patch.object(socket, "getaddrinfo", native), patch.object(socket.socket, "connect", native),
              patch.object(socket.socket, "connect_ex", native), patch.object(socket.socket, "sendto", native)):
            isolate_network(lambda kind, **fields: hits.append(kind))
            with socket.socket() as stream:
                for host, permitted in (("127.0.0.1", True), ("192.0.2.15", False)):
                    for fn in (lambda: socket.getaddrinfo(host, 80), lambda: stream.connect((host, 80)),
                               lambda: stream.connect_ex((host, 80)), lambda: stream.sendto(b"probe", (host, 80))):
                        if permitted:
                            self.assertEqual(fn(), "delegate")
                        else:
                            with self.assertRaises(PermissionError):
                                fn()
            self.assertEqual(hits, ["non_loopback_blocked"] * 4)


class OwnedChildChecks(unittest.IsolatedAsyncioTestCase):
    async def child(self):
        process = await asyncio.create_subprocess_exec(
            sys._base_executable, "-I", "-c", "import sys; print('ready', flush=True); print(sys.stdin.readline().strip(), flush=True)",
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        )
        self.addAsyncCleanup(safety.settle_child, process)
        self.assertEqual((await asyncio.wait_for(process.stdout.readline(), timeout=5)).strip(), b"ready")
        return process

    def guard(self, track, process):
        events = []
        guard = safety.ResourceGuard(track, process, psutil.Process(process.pid),
                                     lambda kind, **data: events.append((kind, data)), lambda: "model-free")
        return guard, events

    async def test_alternating_pressure_settles_and_fresh_child_progresses(self):
        process = await self.child()
        guard, events = self.guard("26b", process)
        cold, tight = SUSTAINED_AVAILABLE_BYTES, SUSTAINED_COMMIT_BYTES
        bad = [{"ram": cold - 1, "commit_headroom": tight}, {"ram": cold, "commit_headroom": tight - 1},
               {"ram": cold - 1, "commit_headroom": tight}]
        with (patch.object(safety, "time", SimpleNamespace(perf_counter=iter((0, 0, 4, 4, 8)).__next__)),
              patch.object(safety, "memory", side_effect=bad)):
            await asyncio.wait_for(guard.watch(), timeout=3)
        self.assertIn("8 continuous", guard.failure)
        self.assertIsNotNone(process.returncode)
        self.assertEqual([kind for kind, _ in events], ["memory_cutoff", "safety_child_settled", "sampled_resources"])
        with self.assertRaises(safety.SafetyRefusal):
            await guard.checkpoint()
        self.assertIsNone(safety.pressure_since(0, 4, cold, tight))

        successor = await self.child()
        fresh, _ = self.guard("cpu", successor)
        with patch.object(safety, "memory", return_value={"ram": safety.E4B_AVAILABLE_BYTES, "commit_headroom": tight}):
            await fresh.checkpoint()
        successor.stdin.write(b"fresh-payload\n")
        await successor.stdin.drain()
        self.assertEqual((await asyncio.wait_for(successor.stdout.readline(), timeout=5)).strip(), b"fresh-payload")
        self.assertEqual(await asyncio.wait_for(successor.wait(), timeout=5), 0)

    async def test_monitor_error_and_between_request_limits_reap(self):
        for condition in ("observer", "low-ram", "private"):
            with self.subTest(condition=condition):
                process = await self.child()
                guard, events = self.guard("cpu", process)
                if condition == "observer":
                    with patch.object(safety, "memory", side_effect=OSError("synthetic observer error")):
                        await asyncio.wait_for(guard.watch(), timeout=3)
                    self.assertIn("observation failed", guard.failure)
                else:
                    ram = safety.E4B_AVAILABLE_BYTES - (condition == "low-ram")
                    private = safety.E4B_PRIVATE_LIMIT_BYTES + (condition == "private")
                    guard.sample = lambda: ({"ram": ram}, SimpleNamespace(private=private))
                    with self.assertRaises(safety.SafetyRefusal):
                        await asyncio.wait_for(guard.checkpoint(), timeout=3)
                self.assertIsNotNone(process.returncode)
                self.assertTrue(any(kind == "safety_child_settled" for kind, _ in events))

    async def test_terminate_timeout_forces_kill_of_only_owned_child(self):
        process = await self.child()
        calls = []

        class GraceTimeout:
            returncode = property(lambda self: process.returncode)
            wait = process.wait
            terminate = lambda self: calls.append("terminate")

            def kill(self):
                calls.append("kill")
                process.kill()

        await safety.settle_child(GraceTimeout(), grace_s=0.01)
        self.assertEqual(calls, ["terminate", "kill"])
        self.assertIsNotNone(process.returncode)


if __name__ == "__main__":
    unittest.main(verbosity=2)
