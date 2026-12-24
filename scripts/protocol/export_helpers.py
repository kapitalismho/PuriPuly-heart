"""Write what the Python app decides in its small helpers to protocol/values/helpers.

python scripts/protocol/export_helpers.py            write every file
python scripts/protocol/export_helpers.py --check    compare with the files already there

clipboard.json    copied texts, and the line each becomes, or null
telemetry.json    settings and an answer of Broker, and what is asked, saved and logged
update.json       answers of GitHub, and the update they mean, or the failure
star.json         saved prompt states and how quiet the app is, and what is shown and saved
"""

from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import logging
import sys
from collections.abc import Awaitable, Callable
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import httpx

ROOT = Path(__file__).resolve().parents[2]
VALUES = ROOT / "protocol/values/helpers"
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

TODAY = "2026-08-05"
NOW = "2026-08-05T12:00:00Z"


async def clipboard() -> list[Any]:
    from puripuly_heart.core.runtime.clipboard import ClipboardRuntime

    texts = (
        "hello",
        "  hello \r\n",
        "two\nlines",
        "\u3000 안녕\x1f\x1c",
        "\u200bhidden\u200b",
        "",
        " \t\r\n",
        "가" * 300,
        "가" * 301,
        "😀" * 300,
        " " + "a" * 300 + " ",
    )
    found = []
    for text in texts:
        lines: list[str] = []

        async def submit(line: str) -> None:
            lines.append(line)

        runtime = ClipboardRuntime(
            watcher_factory=lambda _: SimpleNamespace(start=lambda: None, stop=lambda: None),
            submit_handler=submit,
        )
        await runtime.start()
        for _ in range(2):
            runtime.on_text_from_thread(text.strip())
        for _ in range(4):
            await asyncio.sleep(0)
        await runtime.close()
        assert len(lines) in (0, 2) and len(set(lines)) <= 1
        found.append([text, lines[0] if lines else None])
    return found


def failure(diagnostics: Any) -> dict[str, Any] | None:
    if diagnostics is None:
        return None
    return {
        "operation": diagnostics.operation,
        "code": diagnostics.code,
        "category": diagnostics.category,
        "status": diagnostics.status_code,
        "fields": dict(diagnostics.fields),
    }


ANSWERS: dict[str, tuple[int, str] | None] = {
    "accepted": (200, '{"ok": true}'),
    "created": (201, '{"ok": true, "more": 1}'),
    "refused": (200, '{"ok": false}'),
    "truthy": (200, '{"ok": 1}'),
    "list": (200, "[true]"),
    "text": (200, "thanks"),
    "empty": (204, ""),
    "moved": (302, ""),
    "invalid": (400, '{"ok": true}'),
    "limited": (429, '{"ok": false}'),
    "broken": (503, "<html>"),
}


async def telemetry() -> list[Any]:
    from puripuly_heart.app.services.telemetry_reporting import TelemetryReportingOwner
    from puripuly_heart.core.telemetry import (
        AppActiveDayTelemetryService,
        AppActiveDayTelemetryState,
        HttpAppActiveDayTelemetryClient,
        TelemetryPersistenceResult,
    )

    cases = [
        *((True, "id-1", None, (name, "accepted")) for name in ANSWERS),
        (True, "id-1", None, ("broken", "broken")),
        (True, "id-1", None, ("text", "refused")),
        (False, "id-1", None, ("accepted",)),
        (True, None, None, ("accepted",)),
        (True, "id-1", TODAY, ("accepted",)),
        (True, "id-1", "2026-08-04", ("accepted",)),
        (True, "id-1", "2026-08-06", ("accepted",)),
    ]
    found = []
    for enabled, identifier, last, answers in cases:
        asked: list[Any] = []
        logged: list[Any] = []
        waits: list[float] = []
        saved = [
            AppActiveDayTelemetryState(
                enabled=enabled,
                anonymous_id=identifier,
                last_sent_date_utc=last,
                broker_base_url="https://broker.example/",
            )
        ]

        def answer(request: httpx.Request) -> httpx.Response:
            status, body = ANSWERS[answers[min(len(asked), len(answers) - 1)]]
            asked.append(
                {
                    "method": request.method,
                    "path": request.url.path,
                    "body": json.loads(request.content),
                    "agent": request.headers["user-agent"].split("/")[0],
                }
            )
            return httpx.Response(status, text=body)

        async def persist(updated: AppActiveDayTelemetryState) -> TelemetryPersistenceResult:
            saved.append(updated)
            return TelemetryPersistenceResult(True)

        service = AppActiveDayTelemetryService(
            HttpAppActiveDayTelemetryClient(transport=httpx.MockTransport(answer)),
            diagnostics_sink=lambda _status, metadata: logged.append(
                failure(metadata.get("diagnostics"))
            ),
        )

        async def record(day: str) -> Any:
            return await service.record_app_active_day(
                saved[-1], active_date_utc=day, persist_sent_date=persist
            )

        async def sleep(seconds: float) -> None:
            waits.append(seconds)

        tasks: list[asyncio.Task[Any]] = []

        def spawn(work: Callable[[], Awaitable[None]]) -> asyncio.Task[Any]:
            tasks.append(asyncio.ensure_future(work()))
            return tasks[-1]

        from datetime import datetime

        TelemetryReportingOwner(
            SimpleNamespace(record_app_active_day=record),
            run_background=spawn,
            queue_settings_mutation=spawn,
            clock=lambda: datetime.fromisoformat(NOW),
            sleep=sleep,
        ).schedule_app_active_day_report()
        while pending := [task for task in tasks if not task.done()]:
            await asyncio.gather(*pending)
        found.append(
            {
                "enabled": enabled,
                "anonymous_id": identifier,
                "last_sent": last,
                "answers": [ANSWERS[name] for name in answers],
                "asked": asked,
                "waits": waits,
                "saved": saved[-1].last_sent_date_utc,
                "failures": [entry for entry in logged if entry is not None],
            }
        )
    return found


async def update() -> list[Any]:
    from puripuly_heart.core import network_clients, updater

    page = "https://github.com/kapitalismho/puripuly_heart/releases/download/"
    installer = {"name": "setup.exe", "browser_download_url": page + "setup.exe"}
    archive = {"name": "app.zip", "browser_download_url": page + "app.zip"}
    sums = {"name": "SHA256SUMS.txt", "browser_download_url": page + "SHA256SUMS.txt"}
    tags = (
        "v2.14.0",
        "v2.14.1",
        "2.15",
        "2.14",
        "vv3.0.0",
        "v2.14.0.1",
        "v2.14.0-beta",
        "v2.14.0-beta.1",
        "v2.13.99",
        "v10.0.0",
        "v2.14.1-rc.1",
        "v3-",
        "release-3",
        "",
        "v",
        "V3.0.0",
        " v3.0.0",
        "3.0.0\n",
        "99999999999999999999999.0",
    )
    payloads: list[tuple[int, Any]] = [
        *((200, {"tag_name": tag, "body": "new", "assets": [installer]}) for tag in tags),
        (200, {"tag_name": "v3.0.0"}),
        (200, {"tag_name": "v3.0.0", "body": "text", "assets": []}),
        (200, {"tag_name": "v3.0.0", "body": "text", "assets": [sums, archive, installer]}),
        (200, {"tag_name": "v3.0.0", "body": "text", "assets": [sums]}),
        (200, {"tag_name": "v3.0.0", "body": "text", "assets": [{"name": "setup.exe"}, archive]}),
        (200, {"tag_name": "v3.0.0", "body": "text", "assets": [{}]}),
        (200, {"tag_name": 3}),
        (200, {}),
        (200, []),
        (200, "text"),
        (403, {"message": "rate limited"}),
        (404, {}),
        (500, {"tag_name": "v3.0.0"}),
    ]
    found = []
    logging.disable(logging.CRITICAL)
    for status, payload in payloads:
        body = payload if payload == "text" else json.dumps(payload)

        def client(**_: Any) -> httpx.AsyncClient:
            return httpx.AsyncClient(
                transport=httpx.MockTransport(lambda _request: httpx.Response(status, text=body))
            )

        with (
            patch.object(network_clients, "external_async_client", client),
            patch.object(updater, "__version__", "2.14.0"),
        ):
            try:
                info = await updater.check_for_update()
                outcome = {"update": asdict(info) if info else None}
            except updater.UpdateCheckError as error:
                outcome = {"failure": failure(error.failure_diagnostics)}
        found.append({"status": status, "body": body, **outcome})
    logging.disable(logging.NOTSET)
    return found


async def star() -> list[Any]:
    from datetime import datetime

    from puripuly_heart.app.services import github_star_prompt
    from puripuly_heart.app.services.client_state import service
    from puripuly_heart.app.services.github_star_prompt import GithubStarPromptOwner
    from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext, GithubStarPromptState

    states = [
        GithubStarPromptState(
            clicked=clicked,
            last_shown_at=shown_at,
            show_count=count,
            translation_success_observed=translated,
            eligible_launch_count=launches,
        )
        for clicked, translated, (shown_at, count), launches in itertools.product(
            (False, True),
            (False, True),
            (
                (None, 0),
                ("2026-07-22T12:00:00Z", 1),
                ("2026-07-22T12:00:01Z", 1),
                ("2026-07-22T21:00:00+09:00", 1),
                ("2026-07-22T12:00:00", 2),
                ("2026-07-01T00:00:00+00:00", 0),
                ("last week", 1),
                ("2026-09-01T00:00:00Z", 1),
            ),
            (0, 3, 4, 5, 9),
        )
    ]
    found = []
    for state, noises in itertools.product(states, (None, 0, 1, 2, 3)):
        kept = [
            replace(
                AppSettingsVNext(),
                state=replace(AppSettingsVNext().state, github_star_prompt=state),
            )
        ]

        async def persist(_base: Any, updated: Any) -> bool:
            kept.append(updated)
            return True

        owner = GithubStarPromptOwner(
            settings_provider=lambda: kept[-1],
            persist_settings_state=persist,
            log_save_failure=lambda *_: None,
            runtime_diagnostics_sink=lambda *_: None,
        )
        looked = itertools.count()

        class Launch(dict):
            def __getitem__(self, name: str) -> Any:
                if name == "update":
                    return None if noises is None or next(looked) < noises else {}
                return False

        fake = SimpleNamespace(
            application=SimpleNamespace(
                persist_github_star_prompt_eligible_launch=owner.persist_eligible_launch,
                should_show_github_star_prompt=owner.should_show,
                is_current_github_star_prompt_generation=lambda _: True,
                persist_github_star_prompt_opened=owner.persist_opened,
            ),
            alerts=SimpleNamespace(failed=False),
            changed=lambda: None,
            _signing_in=False,
            _launch=Launch(),
        )
        moment = datetime.fromisoformat(NOW)
        with (
            patch.object(github_star_prompt, "github_star_prompt_utc_now", lambda: moment),
            patch.object(service, "STAR_PROMPT_DELAY", 0),
        ):
            shown = await service.ClientService._offer_star(fake, 1)
        after = kept[-1].state.github_star_prompt
        found.append(
            {"before": asdict(state), "noise_at": noises, "shown": shown, "after": asdict(after)}
        )
    return found


def rows(values: list[Any]) -> bytes:
    listed = ",\n".join(json.dumps(value, ensure_ascii=False) for value in values)
    return f"[\n{listed}\n]\n".encode()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    different = 0
    for name, export in (
        ("clipboard", clipboard),
        ("telemetry", telemetry),
        ("update", update),
        ("star", star),
    ):
        path, written = VALUES / f"{name}.json", rows(asyncio.run(export()))
        if not check:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(written)
        elif not path.is_file() or path.read_bytes() != written:
            print("different:", path.name)
            different = 1
    return different


if __name__ == "__main__":
    raise SystemExit(main())
