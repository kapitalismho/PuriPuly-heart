from __future__ import annotations

import argparse
from contextlib import ExitStack, redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import run as native
import resources
from limits import E4B_AVAILABLE_BYTES, SUSTAINED_COMMIT_BYTES

HTTP_FIXTURE = """
from http.server import BaseHTTPRequestHandler, HTTPServer
import sys
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path not in ('/health', '/props'):
            self.send_error(404)
            return
        body = b'{"fixture": "owned-health"}'
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)
HTTPServer(('127.0.0.1', int(sys.argv[2])), Handler).serve_forever()
"""


class NativeLifecycleTests(unittest.TestCase):
    def test_setup_refusals_record_tail_without_reserving_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.json"
            manifest.write_text('{"schema_version": 1}', encoding="utf-8")
            file_scratch = root / "not-a-directory"
            file_scratch.write_text("fixture", encoding="utf-8")
            labels = ("setup-first", "setup-second", "setup-third")
            arms = [f"cpu/b11537/stock/{label}" for label in labels]
            with patch.object(native, "RESULTS", root / "results"), patch.object(native, "validate_assets") as assets:
                for args, expected in ((["--manifest", str(manifest), "--scratch", str(file_scratch)], "<scratch>"),
                                       (["--manifest", str(root / "missing.json")], "<manifest>")):
                    with self.subTest(expected=expected):
                        output = io.StringIO()
                        with patch.object(sys, "argv", ["run.py", "--scenario", "parse", *args, *arms]), redirect_stdout(output):
                            self.assertEqual(native.main(), 1)
                        emitted = [json.loads(line) for line in output.getvalue().splitlines()]
                        self.assertEqual([r["arm"] for r in emitted], list(labels))
                        self.assertEqual([r["status"] for r in emitted], ["failed", "skipped", "skipped"])
                        self.assertIn(expected, emitted[0]["error"])
                        self.assertTrue(all(labels[0] in row["reason"] for row in emitted[1:]))
                        self.assertFalse((root / "results").exists())
                assets.assert_not_called()

    def test_watchdog_acquisition_failures_reap_child_then_fresh_http_succeeds(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = argparse.Namespace(adapter=None, cohort="default", scenario="probe", expert_trace=False,
                                      tool_parent="owned-fixture", tool_files={}, requests_sha="owned-fixture",
                                      device="Vulkan0", scratch=root)
            launched = []
            constructor = native.Native

            def retain(*argv):
                server = constructor(*argv)
                launched.append(server)
                return server

            def child_argv(*_args, port, **_kwargs):
                return [sys.executable, "-u", "-c", HTTP_FIXTURE, "--port", str(port)]

            def check_health(server, _scenario, _cycle):
                self.assertEqual(server.meta["props"], {"fixture": "owned-health"})
                self.assertIsNone(server.process.poll())
                end = time.monotonic() + 3
                while not any(type(row.get("PrivateUsage")) is int for row in server.observer.samples):
                    self.assertLess(time.monotonic(), end, "no real owned-process private commit sample")
                    time.sleep(.01)

            with ExitStack() as stack:
                stack.enter_context(patch.object(native, "RESULTS", root / "results"))
                stack.enter_context(patch.object(native, "validate_assets", return_value=(Path(sys.executable), root, {})))
                stack.enter_context(patch.object(native, "args_for", side_effect=child_argv))
                stack.enter_context(patch.object(native, "preflight", return_value={"blockers": []}))
                stack.enter_context(patch.object(native, "Native", side_effect=retain))
                stack.enter_context(patch.object(native, "workload", side_effect=check_health))
                stack.enter_context(patch.object(resources, "headroom", return_value={"available_bytes": E4B_AVAILABLE_BYTES + 1}))
                stack.enter_context(redirect_stdout(io.StringIO()))
                for label, owner, member in (("watchdog-construction", native, "Watchdog"),
                                             ("thread-start", threading.Thread, "start")):
                    with self.subTest(label=label), patch.object(owner, member, side_effect=RuntimeError(label)):
                        self.assertEqual(native.one_run(args, {}, {}, "cpu", "b11537", "stock", label), ("failed", True))
                        server = launched[-1]
                        ledger = json.loads((native.RESULTS / label / "record.json").read_text(encoding="utf-8"))
                        self.assertIn(label, ledger["error"])
                        cycle, = ledger["cycles"]
                        self.assertEqual(cycle["pid"], server.process.pid)
                        self.assertNotEqual(server.process.wait(timeout=1), 0)
                        self.assertTrue(server.client.is_closed)
                        self.assertTrue(cycle["owned_exit_observed"])
                        self.assertTrue(cycle["observer"]["sampler_settled"])
                        self.assertFalse(cycle["sampler_started"])
                        self.assertEqual(cycle["health"], [])
                self.assertEqual(native.one_run(args, {}, {}, "cpu", "b11537", "stock", "fresh"), ("completed", True))
                server = launched[-1]
                self.assertTrue(server.meta["sampler_started"])
                self.assertTrue(server.meta["owned_exit_observed"])
                self.assertEqual(server.meta["health"][-1]["result"], 200)
                self.assertTrue(server.client.is_closed)

    def test_private_commit_fail_closed_only_for_live_e4b(self):
        def run_sample(private, *, exit_during_sample=False, expect_stop=False):
            with subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.readline()"],
                                  stdin=subprocess.PIPE, creationflags=subprocess.CREATE_NO_WINDOW) as child:
                sampled, settled = threading.Event(), threading.Event()

                class Sampler:
                    errors, instances = {}, {}

                    def sample(self):
                        if exit_during_sample:
                            child.stdin.write(b"\n")
                            child.stdin.flush()
                            self_status = child.wait(timeout=3)
                            if self_status:
                                raise RuntimeError(f"test child did not exit naturally: {self_status}")
                        sample = {"time": time.perf_counter(), "system_available_physical_bytes": E4B_AVAILABLE_BYTES,
                                  "system_commit_headroom_bytes": SUSTAINED_COMMIT_BYTES} | private
                        sampled.set()
                        return sample

                    def close(self):
                        settled.set()

                watchdog = resources.Watchdog(child, "cpu", None, time.perf_counter())
                with patch.object(resources.METRICS, "Sampler", return_value=Sampler()):
                    try:
                        watchdog.start()
                        self.assertTrue(sampled.wait(3))
                        if expect_stop or exit_during_sample:
                            self.assertTrue(settled.wait(3))
                            code = child.wait(timeout=3)
                            if expect_stop:
                                self.assertNotEqual(code, 0)
                                self.assertEqual(watchdog.resource_stop["reason"], "E4B owned private commit unavailable or invalid")
                            else:
                                self.assertEqual(code, 0)
                                self.assertIsNone(watchdog.resource_stop)
                        else:
                            self.assertIsNone(child.poll())
                            self.assertIsNone(watchdog.resource_stop)
                    finally:
                        watchdog.close()
                        self.assertTrue(settled.is_set())

        for invalid in ({}, {"PrivateUsage": -1}, {"PrivateUsage": False}):
            with self.subTest(invalid=invalid):
                run_sample(invalid, expect_stop=True)
        run_sample({}, exit_during_sample=True)
        run_sample({"PrivateUsage": 4_194_304})


if __name__ == "__main__":
    unittest.main()
