"""Write which programs and outputs the Python version captures to protocol/values/pcsound.

python scripts/protocol/export_pcsound.py            write every file
python scripts/protocol/export_pcsound.py --check    compare with the files already there

programs.json   running processes, the programs offered for them, and the process each program means
outputs.json    outputs, a saved name, and the output that is captured
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
VALUES = ROOT / "protocol/values/pcsound"
sys.path.insert(0, str(ROOT / "src"))

RANDOM_CASES = 120
PATHS = (
    r"C:\VRChat\VRChat.exe",
    r"D:\Games\VRChat\vrchat.EXE",
    r"C:\VRChat\launch.exe",
    r"C:\Discord\app-1\Discord.exe",
    r"C:\Discord\app-2\discord.exe",
    r"C:\Discord\DiscordPTB.exe",
    r"C:\Discord\DiscordCanary.exe",
    r"C:\Discord\DiscordDevelopment.exe",
    r"C:\Discord\DiscordInternal.exe",
    r"\Device\HarddiskVolume9\Discord.exe",
    r"\Device\HarddiskVolume9\Player.exe",
    r"C:\Apps\Alpha\Game.exe",
    r"C:\Apps\Beta\Game.exe",
    r"C:\apps\beta\..\Beta\game.exe",
    r"C:\Apps\Zeta.exe",
    r"C:\Apps\alpha.exe",
    r"C:\Apps\Äpfel.exe",
    r"C:\Apps\Straße.exe",
    r"C:\Apps\STRASSE.exe",
    r"C:\게임\노래방.exe",
    r"C:\Apps\Copy (2).exe",
    r"C:\Apps\Copy (x).exe",
    r"C:\Apps\two.dots.exe",
    r"C:\Apps\...exe",
    r"C:\Apps\.exe",
    r"C:\Apps\Updater.exe",
    r"C:\Apps\My Setup Tool.exe",
    r"C:\Apps\GameLauncher.exe",
    r"C:\Apps\LauncherGame.exe",
    r"C:\Apps\install.exe",
    r"C:\Apps\reinstall.exe",
    r"C:\Apps\uninstall.exe",
    r"C:\Steam\steam.exe",
    r"C:\Steam\steamwebhelper.exe",
    r"C:\Steam\steamservice.exe",
    r"C:\Apps\screensaver.scr",
    r"\\server\share\Shared.exe",
    r"\\?\C:\Apps\Long.exe",
    r"relative\Tool.exe",
    "System",
    "   ",
    None,
)
OUTPUTS = (
    "Speakers (USB Audio) [Loopback]",
    "Headphones (USB Audio) [Loopback]",
    "스피커(USB Audio) [Loopback]",
    "Speakers (USB Audio)",
)


def programs(processes: list[dict[str, Any]]) -> dict[str, Any]:
    from puripuly_heart.app.services.capture.peer_capture_target_application import (
        PeerCaptureTargetApplicationOwner,
    )
    from puripuly_heart.config.process_capture_platform import ProcessCapturePlatformAvailability
    from puripuly_heart.config.process_capture_resolution import (
        ProcessCaptureResolver,
        ProcessSnapshot,
        _target_for_snapshot,
    )

    class Snapshots:
        def snapshots(self) -> tuple[ProcessSnapshot, ...]:
            return tuple(
                ProcessSnapshot(
                    pid=process["pid"],
                    parent_pid=process["parent"] or None,
                    is_current_user=process["own_user"],
                    executable_path=process["path"],
                    instance_id=(
                        f"{process['pid']}:{process['started']}"
                        if process["path"] is not None and process["started"] is not None
                        else None
                    ),
                )
                for process in processes
            )

    snapshots = Snapshots()
    resolver = ProcessCaptureResolver(
        snapshots=snapshots,
        platform_availability=lambda: ProcessCapturePlatformAvailability(available=True),
    )
    targets = {
        target
        for snapshot in snapshots.snapshots()
        if (target := _target_for_snapshot(snapshot)) is not None
    }
    encoded = PeerCaptureTargetApplicationOwner.encode_process_option
    found = []
    for target in sorted(targets, key=encoded):
        resolution = resolver.resolve_for_start(target)
        found.append(
            {
                "target": {"kind": "process", "process": asdict(target)},
                "pid": resolution.pid,
                "missing": resolution.unavailable_reason,
            }
        )
    return {
        "processes": processes,
        "programs": [
            {
                "target": {"kind": "process", "process": asdict(candidate.target)},
                "name": candidate.name,
                "count": PeerCaptureTargetApplicationOwner._process_count(candidate.name),
                "selectable": candidate.enabled,
            }
            for candidate in resolver.enumerate_candidates()
        ],
        "found": found,
    }


def process(pid: int, path: str | None, parent: int = 0, **changes: Any) -> dict[str, Any]:
    return {
        "pid": pid,
        "parent": parent,
        "path": path,
        "own_user": True,
        "started": 1000 + pid,
        **changes,
    }


def random_processes(seed: int) -> list[dict[str, Any]]:
    choose = random.Random(seed)
    pids = choose.sample(range(1, 40), choose.randrange(1, 14))
    paths = choose.sample(PATHS, choose.randrange(1, 6))
    return [
        process(
            pid,
            choose.choice(paths),
            choose.choice((0, 99, *pids)),
            own_user=choose.random() < 0.85,
            started=1000 + pid if choose.random() < 0.9 else None,
        )
        for pid in pids
    ]


def program_cases() -> list[dict[str, Any]]:
    everything = [process(pid, path) for pid, path in enumerate(PATHS, 1)]
    vrchat, launcher = PATHS[0], PATHS[2]
    cases = [
        [],
        everything,
        [process(0, PATHS[14]), process(4, PATHS[14])],
        [process(1, vrchat), process(2, launcher, 1), process(3, vrchat, 2)],
        [process(1, vrchat), process(2, vrchat, 9)],
        [process(1, PATHS[14], 2), process(2, PATHS[15], 1)],
        [process(1, vrchat, 1)],
        [process(1, vrchat, own_user=False), process(2, vrchat, 1)],
        *(random_processes(seed) for seed in range(RANDOM_CASES)),
    ]
    return [programs(processes) for processes in cases]


def output_cases() -> list[dict[str, Any]]:
    from puripuly_heart.core.audio.desktop_source import DesktopLoopbackDeviceResolver

    present = (
        [],
        [OUTPUTS[0]],
        [OUTPUTS[0], OUTPUTS[1]],
        [OUTPUTS[2], OUTPUTS[1], OUTPUTS[3]],
    )
    cases = []
    for outputs in present:
        for default in (None, *outputs):
            for saved in ("", *OUTPUTS, OUTPUTS[0].lower(), f" {OUTPUTS[0]}"):
                resolution = DesktopLoopbackDeviceResolver(
                    devices=outputs, default_device=default
                ).resolve_with_metadata(saved_device_name=saved)
                cases.append(
                    {
                        "outputs": outputs,
                        "default": default,
                        "saved": saved,
                        "captured": resolution.device,
                        "fallback": resolution.used_default_fallback,
                    }
                )
    return cases


def exported() -> dict[str, str]:
    def lines(cases: list[dict[str, Any]]) -> str:
        return "[\n" + ",\n".join(json.dumps(case, ensure_ascii=False) for case in cases) + "\n]\n"

    return {"programs.json": lines(program_cases()), "outputs.json": lines(output_cases())}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    different = []
    for name, content in exported().items():
        path = VALUES / name
        if check:
            if not path.exists() or path.read_text(encoding="utf-8") != content:
                different.append(name)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8", newline="\n")
    if different:
        print("differs:", ", ".join(different))
    return bool(different)


if __name__ == "__main__":
    sys.exit(main())
