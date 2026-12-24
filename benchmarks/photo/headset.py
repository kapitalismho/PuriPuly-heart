"""Stands between the app's core and its photo renderer during a replay.

It passes every message on, starts the renderer with the study's model and an export folder,
and takes the user's part: it pulls the photo, waits for its card and exports the pixels.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

SHOWN = ("completed", "completed_corrected", "partial", "no_text")
ENDED = (*SHOWN, "failed", "expired")
FONTS = "PURIPULY_PHOTO_FONT_DIR"


class Headset:
    def __init__(self, plan: dict) -> None:
        self.plan = plan
        self.exports = Path(plan["export_dir"])
        env = {name: value for name, value in os.environ.items() if name != FONTS}
        self.renderer = subprocess.Popen(
            [plan["renderer"], "--role", "photo"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env={**env, **plan["env"]},
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self.changed = threading.Condition()
        self.sending = threading.Lock()
        self.ready = False
        self.acknowledged = False
        self.photo: dict | None = None
        self.revision = 0
        self.receipts: list[dict] = []

    def tell(self, message: dict) -> None:
        line = json.dumps(message, ensure_ascii=False, separators=(",", ":"))
        with self.sending:
            self.renderer.stdin.write(line.encode("utf-8") + b"\n")
            self.renderer.stdin.flush()

    def from_core(self) -> None:
        for line in sys.stdin.buffer:
            message = json.loads(line)
            if message["type"] == "start":
                message["model"] = self.plan["model"]
                message["runtime"] = self.plan["runtime"]
                message["export_directory"] = self.plan["export_dir"]
            self.tell(message)
            if message["type"] == "photo_snapshot":
                with self.changed:
                    self.photo = message["photo"]
                    self.revision = message["revision"]
                    self.changed.notify_all()
        self.renderer.stdin.close()

    def from_renderer(self) -> None:
        for line in self.renderer.stdout:
            sys.stdout.buffer.write(line)
            sys.stdout.buffer.flush()
            message = json.loads(line)
            with self.changed:
                self.ready |= message["type"] == "photo_ready"
                self.acknowledged |= message["type"] == "photo_shutdown_complete"
                if message["type"] == "photo_state_received":
                    self.receipts.append(message)
                self.changed.notify_all()

    def until(self, reached, within: float, message: str):
        with self.changed:
            if not self.changed.wait_for(reached, within):
                raise TimeoutError(message)

    def export(self, label: str) -> dict:
        self.tell(
            {"type": "photo_debug_export", "photo_id": self.photo["photo_id"], "label": label}
        )
        metadata, pixels = (self.exports / f"{label}{kind}" for kind in (".json", ".png"))
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            if metadata.is_file() and pixels.is_file():
                try:
                    return json.loads(metadata.read_text(encoding="utf-8"))
                except OSError, ValueError:
                    pass
            time.sleep(0.01)
        raise TimeoutError(f"photo_debug_export timed out: {label}")

    def take_part(self) -> dict:
        count = self.plan["block_count"]
        self.until(lambda: self.ready and self.photo, 20.0, "photo offer did not become ready")
        self.tell(
            {
                "type": "photo_probe_pull",
                "photo_id": self.photo["photo_id"],
                "event_id": "benchmark-replay",
            }
        )
        self.until(
            lambda: self.photo["phase"] in ENDED,
            self.plan["answer_seconds"],
            "photo replay did not reach a terminal phase",
        )
        photo, revision = self.photo, self.revision
        if photo["phase"] not in SHOWN:
            raise RuntimeError(photo["failure_code"] or photo["phase"])
        if len(photo["blocks"]) != count:
            raise RuntimeError(
                f"app accepted {len(photo['blocks'])} blocks but response has {count}"
            )
        self.until(
            lambda: any(
                receipt["photo_id"] == photo["photo_id"]
                and receipt["revision"] >= revision
                and receipt["block_count"] == count
                for receipt in self.receipts
            ),
            20.0,
            "the renderer did not accept the final snapshot",
        )
        deadline = time.monotonic() + 60.0
        for probe in range(10**6):
            if len(self.export(f"probe-{probe}")["blocks"]) == count:
                break
            if time.monotonic() >= deadline:
                raise TimeoutError("the renderer did not compose every response block")
            time.sleep(0.02)
        time.sleep(self.plan["fade_wait_ms"] / 1000.0)
        exported = len(self.export("app")["blocks"])
        if exported != count:
            raise RuntimeError(f"exported {exported} blocks but response has {count}")
        return {
            "phase": photo["phase"],
            "snapshot_block_count": len(photo["blocks"]),
            "exported_block_count": exported,
        }

    def write(self, name: str, value: dict) -> None:
        part = self.exports / f"{name}.part"
        part.write_text(json.dumps(value), encoding="utf-8")
        part.replace(self.exports / f"{name}.json")

    def play(self) -> None:
        try:
            shown = self.take_part()
        except (TimeoutError, RuntimeError, OSError) as error:
            shown = {"error": str(error)}
        self.write("shown", shown)

    def run(self) -> int:
        speaking = threading.Thread(target=self.from_renderer)
        speaking.start()
        for work in (self.from_core, self.play):
            threading.Thread(target=work, daemon=True).start()
        speaking.join()
        code = self.renderer.wait()
        self.write("ended", {"last_exit_code": code, "shutdown_acknowledged": self.acknowledged})
        return code


if __name__ == "__main__":
    plan = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    code = Headset(plan).run()
    sys.stdout.flush()
    os._exit(code)
