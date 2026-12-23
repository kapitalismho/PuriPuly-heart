"""Write what the Python core says to Qwen Audio and ElevenLabs Scribe, what it makes of their
answers, and how the free tier chooses, to protocol/values/{qwen,scribe,free_tier}.

python scripts/protocol/export_qwen_scribe.py            write every file
python scripts/protocol/export_qwen_scribe.py --check    compare with the files already there

qwen/openings.json       address, header and first message for languages, hosts and vocabularies
qwen/texts.json          native messages of one segment, and the texts after each of them
qwen/failures.json       category and "try again" of native codes, close codes and refusals
scribe/openings.json     address and header
scribe/texts.json        native messages of one session, and the texts and speakers after each
scribe/failures.json     category and "try again" of every reason
free_tier/choices.json   failures, answers and key changes, and the member opened after each
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import random
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import parse_qsl, urlsplit

ROOT = Path(__file__).resolve().parents[2]
VALUES = ROOT / "protocol/values"
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from websockets.datastructures import Headers  # noqa: E402
from websockets.exceptions import (  # noqa: E402
    ConnectionClosed,
    ConnectionClosedError,
    ConnectionClosedOK,
    InvalidStatus,
)
from websockets.frames import Close  # noqa: E402
from websockets.http11 import Response  # noqa: E402

from puripuly_heart.app.wiring import wiring_stt_factory as wiring  # noqa: E402
from puripuly_heart.config.provider_values import STTProviderName  # noqa: E402
from puripuly_heart.config.runtime_resolution import resolve_stt_config  # noqa: E402
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext  # noqa: E402
from puripuly_heart.core.language import SUPPORTED_LANGUAGES  # noqa: E402
from puripuly_heart.core.stt import rolling  # noqa: E402
from puripuly_heart.core.stt.backend import (  # noqa: E402
    STTFinalSpeakerEvidence,
    STTProviderEpochEnded,
    STTProviderTurnTerminal,
    STTProviderTurnUpdate,
    STTSessionProjection,
)
from puripuly_heart.core.stt.diagnostics import recognition_failure_diagnostics  # noqa: E402
from puripuly_heart.providers.stt.elevenlabs_scribe import (  # noqa: E402
    _SCRIBE_ERRORS,
    scribe_keyterms,
)
from puripuly_heart.providers.stt.qwen_audio_diagnostics import (  # noqa: E402
    _NATIVE_FAILURES,
    annotate_qwen_failure,
)
from tests.helpers.scoped_provider_sessions import FakeScribeWebSocket  # noqa: E402
from tests.providers import test_elevenlabs_scribe_reuse as scribe_fakes  # noqa: E402
from tests.providers import test_qwen_audio as qwen_fakes  # noqa: E402

KEY = "synthetic-key"
SEED = 719
WORDS = (
    "Hello",
    " there",
    "안녕하세요",
    "세상",
    "。",
    "こんにちは",
    "world.",
    "!",
    "(so)",
    "na\u00efve ",
)
VOCABULARIES: tuple[tuple[str, ...], ...] = (
    (),
    ("PuriPuly", " 푸리풀리 ", "a term that is longer than twenty letters", "PuriPuly", ""),
    tuple(f"word {number}" for number in range(70)),
)
SECRETS = SimpleNamespace(get=lambda _name: KEY)


async def settled() -> None:
    for _ in range(40):
        await asyncio.sleep(0)


def settings_for(
    provider: str,
    *,
    source: str = "en",
    expected: tuple[str, ...] | None = None,
    region: str = "beijing",
    host: str = "",
    vocabulary: tuple[str, ...] = (),
    speakers: bool = False,
) -> AppSettingsVNext:
    settings = AppSettingsVNext()
    intent = settings.intent
    endpoint = replace(
        getattr(intent.translation.qwen, region),
        endpoint_mode="workspace_dedicated" if host else "legacy_shared",
        api_host=host,
    )
    return replace(
        settings,
        intent=replace(
            intent,
            languages=replace(
                intent.languages,
                source_language=source,
                peer_source_language=source,
                peer_source_mode="manual" if expected is None else "auto",
                peer_expected_languages=list(expected or ("en",)),
            ),
            stt=replace(
                intent.stt,
                provider=provider,
                custom_vocabulary_enabled=True,
                custom_terms={source: list(vocabulary)},
                elevenlabs_scribe=replace(
                    intent.stt.elevenlabs_scribe, enable_speaker_diarization=speakers
                ),
            ),
            peer_stt=replace(intent.peer_stt, provider=provider),
            translation=replace(
                intent.translation,
                qwen=replace(intent.translation.qwen, region=region, **{region: endpoint}),
            ),
        ),
    )


def backend_for(settings: AppSettingsVNext, channel: str) -> Any:
    resolve = (
        wiring.self_stt_runtime_intent_from_vnext
        if channel == "self"
        else wiring.peer_stt_runtime_intent_from_vnext
    )
    return wiring.create_stt_backend_from_resolved_config(
        resolve_stt_config(resolve(settings)), secrets=SECRETS
    )


def cases(provider: str) -> list[tuple[str, dict[str, Any]]]:
    codes = sorted(SUPPORTED_LANGUAGES)
    found = [("peer", {"source": code}) for code in codes]
    found += [("self", {"source": code, "vocabulary": VOCABULARIES[1]}) for code in codes[:3]]
    found += [("self", {"source": "ko", "vocabulary": words}) for words in VOCABULARIES]
    found += [
        ("peer", {"expected": expected})
        for expected in (("ko",), ("en", "ja", "zh-CN", "zh-TW", "ko", "de", "fr"), ("he", "ru"))
    ]
    if provider == "qwen_audio":
        workspace = {
            "beijing": "ws-one.cn-beijing.maas.aliyuncs.com",
            "singapore": "ws-two.ap-southeast-1.maas.aliyuncs.com",
        }
        for region, host in workspace.items():
            found += [("peer", {"region": region}), ("self", {"region": region, "host": host})]
    else:
        found += [("peer", {"speakers": True}), ("self", {"speakers": True})]
        found += [("peer", {"speakers": True, "expected": ("ko", "en")})]
    return found


async def qwen_openings() -> list[dict[str, Any]]:
    openings = []
    for channel, chosen in cases("qwen_audio"):
        backend = backend_for(settings_for("qwen_audio", **chosen), channel)
        factory = qwen_fakes.SocketFactory()
        backend.websocket_factory = factory
        session = await backend.open_session(projection=STTSessionProjection("scoped", "epoch-1"))
        turn = qwen_fakes.request(channel)
        await session.begin_turn(turn)
        await qwen_fakes.send(session, turn, count=512)
        (address,), options = factory.options[0]
        message = json.loads(factory.sockets[0].sent[0])
        message["header"]["task_id"] = "task"
        openings.append(
            {
                "channel": channel,
                **chosen,
                "address": address,
                "headers": options["additional_headers"],
                "message": message,
            }
        )
        await session.abort_for_toggle_off()
    return openings


def qwen_message(choose: random.Random, number: int) -> tuple[dict[str, Any], int]:
    text = "".join(choose.choices(WORDS, k=choose.randint(1, 3)))
    kind = choose.choices(
        ("interim", "final", "again", "zero", "blank", "empty", "heartbeat", "old", "broken"),
        (8, 6, 1, 1, 2, 1, 1, 0.3, 0.3),
    )[0]
    sentence: dict[str, Any] = {"text": text, "sentence_id": number, "sentence_end": True}
    if kind == "interim":
        sentence |= {"sentence_end": False, "sentence_id": number + 1}
    elif kind == "blank":
        sentence |= {"sentence_end": False, "text": choose.choice(("", "  "))}
    elif kind == "heartbeat":
        sentence["heartbeat"] = True
    elif kind == "zero":
        sentence["sentence_id"] = 0
    elif kind in ("final", "empty"):
        number += choose.randint(1, 2)
        sentence["sentence_id"] = choose.choice((number, str(number)))
        if kind == "empty":
            sentence["text"] = ""
    elif kind == "old":
        sentence["sentence_id"] = -1
    elif kind == "broken":
        sentence |= choose.choice(({"sentence_id": None}, {"text": None, "sentence_id": 999}))
    return {"payload": {"output": {"sentence": sentence}}}, number


def heard(event: Any) -> dict[str, Any]:
    if isinstance(event, STTProviderTurnUpdate):
        return {
            "guess": event.text,
            "stable": event.stability == "stable",
            "keeps": event.non_retracting_empty,
        }
    return {"outcome": event.outcome, "text": event.text}


async def qwen_texts() -> list[dict[str, Any]]:
    sequences = []
    for seed in range(120):
        choose = random.Random(SEED + seed)
        channel = choose.choice(("self", "peer"))
        session, factory = await qwen_fakes.open_session(channel, task_finish_timeout_s=30)
        events: list[Any] = []
        collecting = asyncio.create_task(qwen_fakes.collect(session, events))
        turn = qwen_fakes.request(channel)
        await session.begin_turn(turn)
        await qwen_fakes.send(session, turn, count=512)
        socket = factory.sockets[0]
        task = socket.task_ids[0]
        steps: list[Any] = []
        number = 0

        async def say(message: dict[str, Any], event: str) -> None:
            seen = len(events)
            message = {"header": {"event": event}, **message}
            named = {**message, "header": {"event": event, "task_id": task}}
            await socket.push(named)
            await settled()
            steps.append({"message": message, "heard": [heard(new) for new in events[seen:]]})

        for _ in range(choose.randint(0, 9)):
            message, number = qwen_message(choose, number)
            await say(message, "result-generated")
        if not any("outcome" in told for step in steps for told in step["heard"]):
            if choose.random() < 0.9:
                await qwen_fakes.seal(session, turn)
                steps.append("end")
            await say({}, "task-finished")
        await session.abort_for_toggle_off()
        await collecting
        sequences.append({"channel": channel, "steps": steps})
    return sequences


def closed(code: int | None) -> ConnectionClosed:
    frame = None if code is None else Close(code, "")
    kind = ConnectionClosedOK if code in (1000, 1001) else ConnectionClosedError
    error = kind(frame, None)
    if code is None:
        error.__cause__ = ConnectionResetError()
    return error


def refused(status: int) -> InvalidStatus:
    return InvalidStatus(Response(status, "", Headers(), b""))


CLOSE_CODES = (None, 1000, 1001, 1002, 1003, 1007, 1008, 1009, 1011, 1012, 1013, 1014, 4000)
STATUSES = (301, 400, 401, 402, 403, 404, 408, 422, 429, 500, 501, 502, 503, 504)


def qwen_failures() -> list[dict[str, Any]]:
    causes = [
        *(("native", code) for code in (*_NATIVE_FAILURES, "Arrearage")),
        *(("close", code) for code in CLOSE_CODES),
        *(("status", status) for status in STATUSES),
        ("transport", "timeout"),
        ("transport", "network"),
    ]
    failures = []
    for kind, value in causes:
        error = {
            "native": lambda: RuntimeError("native"),
            "close": lambda: closed(value),
            "status": lambda: refused(value),
            "transport": lambda: TimeoutError() if value == "timeout" else ConnectionError(),
        }[kind]()
        native = value if kind == "native" else None
        known = annotate_qwen_failure(
            error,
            channel="peer",
            operation="readiness",
            reason="provider_task_failed" if native else "provider_not_ready",
            native_code=native,
        )
        report = known.failure_diagnostics
        engine = SimpleNamespace(
            channel="peer", _generic_turn_recovery=lambda provider: provider != "qwen_audio"
        )
        failures.append(
            {
                kind: value,
                "category": report.category,
                "code": report.code,
                "fields": {
                    name: report.fields[name]
                    for name in ("qwen_native_code", "qwen_failure_kind", "ws_close_code")
                    if name in report.fields
                },
                "again": retryable(engine, known, "qwen_audio"),
            }
        )
    return failures


def retryable(engine: Any, error: BaseException, provider: str) -> bool:
    from puripuly_heart.core.stt.scoped_engine import ScopedRecognitionEngine

    return ScopedRecognitionEngine._retryable_connection_error(engine, error, provider)


async def scribe_openings() -> list[dict[str, Any]]:
    openings = []
    for channel, chosen in cases("elevenlabs_scribe"):
        backend = backend_for(settings_for("elevenlabs_scribe", **chosen), channel)
        seen: list[tuple[str, dict[str, str]]] = []

        async def connect(url: str, *, additional_headers: dict[str, str]) -> Any:
            seen.append((url, additional_headers))
            return FakeScribeWebSocket()

        backend.websocket_factory = connect
        session = await backend.open_session(projection=STTSessionProjection("scoped", "epoch-1"))
        await session.close()
        url, headers = seen[0]
        openings.append(
            {
                "channel": channel,
                **chosen,
                "address": urlsplit(url)._replace(query="").geturl(),
                "query": parse_qsl(urlsplit(url).query),
                "headers": headers,
            }
        )
    return openings


def runs(speaker_runs: Any) -> list[list[Any]]:
    return [[run.text, run.speaker_id] for run in speaker_runs]


async def scribe_texts() -> list[dict[str, Any]]:
    sequences = []
    for seed in range(120):
        choose = random.Random(SEED + seed)
        diarize = choose.random() < 0.75
        socket = FakeScribeWebSocket("native-session")
        session, _ = await scribe_fakes._session(socket, diarize=diarize)
        events: list[Any] = []

        async def collect() -> None:
            async for event in session.turn_events():
                events.append(event)

        collecting = asyncio.create_task(collect())
        turns: dict[Any, int] = {}
        steps: list[dict[str, Any]] = []
        committed: list[str] = []

        def tell(event: Any) -> dict[str, Any] | None:
            if isinstance(event, STTProviderTurnUpdate):
                return {"guess": event.text, "turn": turns[event.identity]}
            if isinstance(event, STTProviderTurnTerminal):
                return {
                    "outcome": event.outcome,
                    "turn": turns[event.identity],
                    "text": event.text,
                    "speakers": runs(event.final_speaker_runs),
                }
            if isinstance(event, STTFinalSpeakerEvidence):
                merge = event.speaker_merge
                return {
                    "revised": [
                        {
                            "turn": turns[revision.identity],
                            "speakers": runs(revision.final_speaker_runs),
                        }
                        for revision in event.revisions
                    ],
                    "merged": merge and [merge.from_speaker_id, merge.to_speaker_id],
                }
            assert isinstance(event, STTProviderEpochEnded)
            return {"ended": event.reason, "again": event.failure_retryable}

        async def say(kind: str, **fields: Any) -> None:
            seen = len(events)
            socket.push(kind, **fields)
            await settled()
            steps.append(
                {
                    "message": {"message_type": kind, **fields},
                    "heard": [tell(new) for new in events[seen:]],
                }
            )

        def words(text: str) -> list[dict[str, Any]]:
            parts, rest = [], text
            while rest:
                length = choose.randint(1, len(rest))
                speaker = choose.choice(("a", "b", "c", None))
                parts.append({"text": rest[:length], "speaker_id": speaker})
                rest = rest[length:]
            return parts

        async def identify() -> None:
            index = choose.randrange(len(committed) + 1)
            text = committed[index] if index < len(committed) else "unknown"
            found = words(text)
            if choose.random() < 0.1:
                found.append({"text": "extra"})
            await say("diarized_transcript", segment_index=index, text=text, words=found)

        for number in range(choose.randint(1, 6)):
            if any("ended" in told for step in steps for told in step.get("heard", ())):
                break
            turn = scribe_fakes._request(number + 1, channel="peer")
            turns[turn.identity] = number
            await session.begin_turn(turn)
            steps.append({"begin": number})
            for _ in range(choose.randint(0, 3)):
                await say("partial_transcript", text="".join(choose.choices((*WORDS, ""), k=2)))
            if choose.random() < 0.04:
                await say(choose.choice(sorted(_SCRIBE_ERRORS)), error="private")
                break
            await scribe_fakes._seal(session, turn)
            steps.append({"end": number})
            if choose.random() < 0.3:
                await identify()
            if number and choose.random() < 0.2:
                await say("committed_transcript", text="Repeated.", segment_index=number - 1)
            text = choose.choice(("", "  ", " Said by two. ", "Said.", "네, 그래요 "))
            fields: dict[str, Any] = {"text": text, "segment_index": number}
            if choose.random() < 0.05:
                fields |= choose.choice(
                    ({"segment_index": number + 1}, {"segment_index": -1}, {"text": None})
                )
            elif not diarize and choose.random() < 0.5:
                del fields["segment_index"]
            await say("committed_transcript", **fields)
            committed.append(text)
            for _ in range(choose.randint(0, 3)):
                if choose.random() < 0.5:
                    await identify()
                else:
                    origin, target = choose.choices(("a", "b", "c", "d", ""), k=2)
                    await say("speakers_merged", from_speaker_id=origin, to_speaker_id=target)
        await session.close()
        await collecting
        sequences.append({"speakers": diarize, "steps": steps})
    return sequences


async def scribe_failures() -> dict[str, Any]:
    reasons = []
    for name in sorted(_SCRIBE_ERRORS):
        socket = FakeScribeWebSocket()
        session, _ = await scribe_fakes._session(socket)
        turn = scribe_fakes._request(1)
        await session.begin_turn(turn)
        socket.push(name, error="private")
        await settled()
        async for event in session.turn_events():
            if isinstance(event, STTProviderTurnTerminal):
                reasons.append(
                    {
                        "error": name,
                        "category": event.failure_diagnostics.category,
                        "again": event.failure_retryable,
                    }
                )
                break
        await session.close()
    opening = []
    engine = SimpleNamespace(channel="peer", _generic_turn_recovery=lambda _provider: True)
    for kind, value in (
        *(("close", code) for code in CLOSE_CODES if code != 1000),
        *(("status", status) for status in STATUSES),
        ("transport", "timeout"),
        ("transport", "network"),
    ):
        error: BaseException = {
            "close": lambda: closed(value),
            "status": lambda: refused(value),
            "transport": lambda: TimeoutError() if value == "timeout" else ConnectionError(),
        }[kind]()
        report = recognition_failure_diagnostics(
            error,
            provider="elevenlabs_scribe",
            channel="peer",
            operation="readiness",
            reason="provider_not_ready",
        )
        opening.append(
            {
                kind: value,
                "category": report.category,
                "again": retryable(engine, error, "elevenlabs_scribe"),
            }
        )
    vocabularies = [
        {"terms": list(terms), "kept": list(scribe_keyterms(terms))} for terms in VOCABULARIES
    ]
    return {"errors": reasons, "opening": opening, "vocabularies": vocabularies}


FAILURES: dict[str, tuple[str, int | None]] = {
    "network": ("network", None),
    "auth": ("auth", 401),
    "quota": ("quota", None),
    "busy": ("rate_limit", 429),
    "unpaid": ("unknown", 402),
}


async def free_tier_choices() -> list[dict[str, Any]]:
    names = rolling._ROLLING_PRIORITY_ORDER
    sequences = []

    def failure(kind: str, name: STTProviderName) -> Exception:
        category, status = FAILURES[kind]
        error = RuntimeError("scribe_quota_exceeded" if kind == "quota" else "failed")
        report = recognition_failure_diagnostics(
            None, provider=name.value, channel="peer", operation="receive", reason="failed"
        )
        error.failure_diagnostics = replace(report, category=category, status_code=status)
        return error

    for seed in range(150):
        choose = random.Random(SEED + seed)
        chosen = [name for name in names if choose.random() < 0.8] or [names[1]]
        keys = {name: rolling.RollingMemberCredential() for name in names}
        for name in names:
            keys[name].update(choose.choice(("first", "first", "")))
        planned: dict[STTProviderName, str | None] = {}
        opened: list[str] = []

        class Backend:
            def __init__(self, name: STTProviderName) -> None:
                self.name = name

            async def open_session(self, *, projection: Any) -> Any:
                opened.append(self.name.value)
                if (kind := planned.get(self.name)) is not None:
                    raise failure(kind, self.name)
                return SimpleNamespace(close=None)

        def definition(name: STTProviderName) -> Any:
            binding = rolling.RollingMemberBinding(
                name=name, build=lambda _key: Backend(name), credential=keys[name]
            )
            return rolling.RollingProviderDefinition(
                name=name,
                build_backend=binding.build_backend,
                is_configured=binding.is_configured,
                classify_error=lambda error: {
                    "auth": "auth",
                    "quota": "quota",
                }.get(error.failure_diagnostics.category, "transient"),
                refresh=binding.refresh,
                prepare_backend=binding.prepare_backend,
            )

        tier = rolling.RollingSTTBackend(tuple(map(definition, chosen)), channel="peer")
        steps: list[dict[str, Any]] = []
        session: Any = None
        first_keys = {name.value: bool(keys[name].value) for name in names}
        for _ in range(14):
            event = choose.choice(("open", "open", "fails", "answers", "key"))
            step: dict[str, Any] = {"event": event}
            if event == "open":
                planned.clear()
                planned.update({name: choose.choice((None, None, *FAILURES)) for name in chosen})
                opened.clear()
                step["failures"] = {name.value: kind for name, kind in planned.items() if kind}
                try:
                    session = await tier.open_session(
                        projection=STTSessionProjection("scoped", "epoch-1")
                    )
                except Exception as error:
                    session = None
                    step["unpaid"] = isinstance(error, rolling.RollingAmbiguousPaymentError)
                step["opened"] = list(opened)
                step["serves"] = session and session.definition.name.value
            elif event == "key":
                name = choose.choice(names)
                key = choose.choice(("first", "second", ""))
                keys[name].update(key)
                step |= {"member": name.value, "key": key}
            elif session is None:
                continue
            elif event == "fails":
                kind = choose.choice(tuple(FAILURES))
                ended = tier._observe_terminal(
                    session.definition,
                    STTProviderEpochEnded(
                        provider_epoch_id="epoch-1",
                        orderly=False,
                        reason="failed",
                        failure_diagnostics=failure(
                            kind, session.definition.name
                        ).failure_diagnostics,
                    ),
                    "peer",
                )
                session = None
                step |= {"failure": kind, "again": ended.failure_retryable}
            else:
                continue
            states = {
                status.name.value: status.state.value in ("auth_failed", "free_quota_exhausted")
                for status in tier.statuses()
            }
            step["out"] = [name for name, out in states.items() if out]
            steps.append(step)
        sequences.append(
            {
                "chosen": [name.value for name in chosen],
                "keys": {name: "first" if known else "" for name, known in first_keys.items()},
                "steps": steps,
            }
        )
    return sequences


async def exported() -> dict[str, str]:
    logging.disable(logging.CRITICAL)
    values = {
        "qwen/openings.json": await qwen_openings(),
        "qwen/texts.json": await qwen_texts(),
        "qwen/failures.json": qwen_failures(),
        "scribe/openings.json": await scribe_openings(),
        "scribe/texts.json": await scribe_texts(),
        "scribe/failures.json": await scribe_failures(),
        "free_tier/choices.json": await free_tier_choices(),
    }
    return {
        name: json.dumps(value, ensure_ascii=False, indent=1) + "\n"
        for name, value in values.items()
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    different = []
    for name, content in asyncio.run(exported()).items():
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
