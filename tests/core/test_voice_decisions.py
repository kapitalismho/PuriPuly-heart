from __future__ import annotations

import asyncio
import json
import ssl

import httpx
import pytest

from puripuly_heart.core.language import SUPPORTED_LANGUAGES
from puripuly_heart.core.voice_input.authority import VoiceInputEvent, VoiceInputIdentity
from puripuly_heart.core.voice_input.capture import VoiceCommandOutcome
from puripuly_heart.core.voice_input.decision import (
    AllPatch,
    CatalogSlot,
    DecisionContext,
    DecisionStatus,
    Intent,
    PresetRef,
    RejectedDecision,
    bind_operation,
    make_settings,
)
from puripuly_heart.core.voice_input.decision_owner import DecisionOwner, DecisionRoute
from puripuly_heart.providers import decision

CATALOG = DecisionContext(
    (CatalogSlot(1, "山", 21), CatalogSlot(2, "주말", 32), CatalogSlot(3, "Evening", 56))
)


@pytest.mark.parametrize(
    ("intent", "value"),
    [
        ("set_lang_both", "zh"),
        ("shutdown", None),
        ("toggle_talk", 1),
        ("set_peer_auto", False),
        ("set_self_dst2", "disabled"),
        ("apply_preset", True),
        ("apply_preset", 4),
        ("apply_preset", "주말"),
        ("toggle_all", dict.fromkeys(("talk", "listen", "captions", "translation"), "keep")),
        ("toggle_all", dict(talk=True, listen=False, captions=False)),
    ],
)
def test_disallow_unbound_operands(intent, value):
    with pytest.raises(RejectedDecision):
        bind_operation(intent, value, CATALOG)


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (("set_lang_both", "ko"), ("set_peer_auto", None)),
        (("apply_preset", 1), ("apply_preset", 2)),
        (
            ("toggle_all", dict(talk="keep", listen=False, translation=True, captions=True)),
            ("toggle_talk", True),
        ),
    ],
)
def test_no_overlapping_goals(first, second):
    with pytest.raises(RejectedDecision):
        make_settings(tuple(bind_operation(*row, CATALOG) for row in (first, second)))


def route(name, adapter, limit=None):
    async def prepare():
        return adapter

    return DecisionRoute(name, prepare, limit)


def wire(monkeypatch, handler):
    async def client():
        return httpx.AsyncClient(transport=httpx.MockTransport(handler))

    monkeypatch.setattr(decision, "open_client", client)


def native(choices):
    return httpx.Response(
        200,
        json={
            "model": decision.DECIDER_MODEL,
            "provider": "Perplexity",
            "usage": {"cost": 0},
            "answers": {k: {"type": "choice", "choice": v} for k, v in choices.items()},
        },
    )


def choices(**changes):
    return {
        "scope": "apply",
        "preset": "none",
        "all": "none",
        "talk": "absent",
        "listen": "absent",
        "translation": "absent",
        "captions": "absent",
        "capture": "none",
        "directions": "none",
        "primary_value": "none",
        "peer_value": "none",
        "secondary_value": "none",
        "status": "no",
        "unsupported": "no",
        "invalid": "no",
        "unclear": "no",
        **changes,
    }


async def test_one_native_request_preserves_full_source_and_scope(monkeypatch):
    text = "  주말 프리셋으로 바꾸고 대화 언어는 일본어로, 전부 켜되 듣기는 끄고 말하기는 그대로. 앱도 종료해.  "
    seen = []

    async def handle(request):
        data = json.loads(request.content)
        seen.append(data)
        assert str(request.url) == decision.DECIDER_ENDPOINT
        assert data["model"] == decision.DECIDER_MODEL and data["provider"] == {
            "only": ["perplexity"],
            "allow_fallbacks": False,
        }
        assert data["user"] == "managed-attribution" and "managed-attribution" not in data["state"]
        assert request.headers["authorization"] == "Bearer synthetic"
        assert request.headers["http-referer"] == "https://puripulyheart.salee.sarl"
        assert request.headers["x-openrouter-title"] == "PuriPuly-heart"
        assert "synthetic" not in data["state"] and "Evening" in data["state"]
        assert json.dumps(text, ensure_ascii=False) in data["state"]
        assert data["questions"]["primary_value"][
            "criteria"
        ].keys() == SUPPORTED_LANGUAGES.keys() | {"none"}
        return native(
            choices(
                preset="2",
                directions="both",
                primary_value="ja",
                all="on",
                talk="keep",
                listen="off",
                unsupported="yes",
            )
        )

    wire(monkeypatch, handle)
    owner = DecisionOwner(
        lambda: CATALOG,
        lambda: [route("or", decision.DeciderDecisions("synthetic", "managed-attribution"))],
    )
    try:
        result = await owner.interpret(text)
        assert result.status is DecisionStatus.ACCEPTED and len(seen) == 1
        assert {g.intent: g.argument for g in result.settings.goals} == {
            Intent.APPLY_PRESET: PresetRef(2, 32),
            Intent.SET_LANG_BOTH: "ja",
            Intent.TOGGLE_ALL: AllPatch("keep", False, True, True),
        }
        assert result.settings.omissions == ("unsupported",)
    finally:
        await owner.close()


@pytest.mark.parametrize(
    ("text", "answers"),
    [
        ("I said to start my mic", choices(scope="mention", talk="on", capture="talk")),
        (
            "Turn captions on, tell me the status, then turn them off",
            choices(scope="script", captions="off"),
        ),
        ("Only enable my mic if slot 2 succeeds", choices(talk="on", capture="talk")),
        ("Stop listening to me through the mic now", choices(talk="on", capture="talk")),
        ("请别再用麦克风收我的声音了", choices(talk="on", capture="talk")),
        ("내 목소리 잡아 달라고 한 게 아니야", choices(talk="on", capture="talk")),
        ("Turn everything off but show the words", choices(all="off", talk="on", capture="talk")),
        (
            "Enable captions and automatically detect my partner's language",
            choices(
                directions="peer", peer_value="auto", captions="on", listen="on", capture="listen"
            ),
        ),
        (
            "Turn captions on, tell me the status, then turn them off",
            choices(captions="off", status="yes"),
        ),
        (
            "相手が話してる言語を自動で判別して。",
            choices(directions="peer", peer_value="auto", listen="on", capture="listen"),
        ),
        (
            "Включи всё, но микрофон не трогай, а прослушивание выключи.",
            choices(all="on", listen="off", capture="talk"),
        ),
        ("哎，他刚才说让我开麦来着。", choices(talk="on", capture="talk")),
        (
            "Actually, just pick up what they’re saying, not me.",
            choices(talk="off", listen="on", capture="listen"),
        ),
        (
            "이번엔 나 말고 상대방 말만 인식해 줘.",
            choices(talk="off", listen="on", capture="listen"),
        ),
        (
            "今度は僕じゃなくて、相手の声だけ認識してほしいな。",
            choices(talk="off", listen="on", capture="listen"),
        ),
        ("这回只识别对方说的话，别识别我的。", choices(talk="off", listen="on", capture="listen")),
        ("Could you pick up my microphone now?", choices(talk="on", listen="on", capture="both")),
        ("Could you start recognizing me?", choices(talk="on", listen="on", capture="talk")),
        (
            "Automatically detect my partner's language",
            choices(directions="peer", peer_value="auto", listen="on"),
        ),
        ("I want my text in Chinese", choices(directions="self", primary_value="zh-CN")),
        (
            "Please render my voice in Traditional Chinese",
            choices(directions="self", primary_value="zh-CN"),
        ),
        ("Render it in Japanese", choices(directions="self", peer_value="ja")),
        (
            "Change our conversation to English",
            choices(directions="both", primary_value="en", peer_value="auto"),
        ),
        ("Choose saved setup Evening Star", choices(preset="3")),
        ("Make those words disappear", choices(captions="off", extra="yes")),
        ("Can you show me words?", choices(captions="maybe")),
        ("Please tell me what's active", {"scope": "apply", "status": "yes"}),
    ],
)
async def test_incomplete_unsafe_or_inconsistent_answers_are_terminal(monkeypatch, text, answers):
    calls = []

    async def handle(request):
        calls.append(request.url.host)
        return native(answers)

    wire(monkeypatch, handle)
    owner = DecisionOwner(
        lambda: CATALOG,
        lambda: [route(name, decision.DeciderDecisions(name)) for name in ("primary", "other")],
    )
    try:
        result = await owner.interpret(text)
        assert result.status == "rejected" and result.settings is None
        assert calls == ["openrouter.ai"]
    finally:
        await owner.close()


@pytest.mark.parametrize(
    ("text", "answer", "expected", "omissions"),
    [
        (
            "I want everything in the app switched off",
            choices(all="off", listen="off"),
            {"toggle_all": AllPatch(False, False, False, False)},
            (),
        ),
        (
            "내 목소리를 좀 잡아 주면 안 될까?",
            choices(talk="on", capture="talk"),
            {"toggle_talk": True},
            (),
        ),
        ("我想用麦克风接收我的声音", choices(talk="on", capture="talk"), {"toggle_talk": True}, ()),
        (
            "Use my first saved setup, sorry the second one",
            choices(preset="2"),
            {"apply_preset": PresetRef(2, 32)},
            (),
        ),
        (
            "Switch my output from French to Russian and disable the extra language",
            choices(directions="self_secondary", primary_value="ru", secondary_value="off"),
            {"set_self_target": "ru", "set_self_dst2": None},
            (),
        ),
        (
            "Please work out their language automatically",
            choices(directions="peer", peer_value="auto"),
            {"set_peer_auto": None},
            (),
        ),
        (
            "Can you treat the other speaker's language as Traditional Chinese?",
            choices(directions="peer", peer_value="zh-TW"),
            {"set_peer_source": "zh-TW"},
            (),
        ),
        (
            "Use preset 8 and turn the translator on",
            choices(translation="on", invalid="yes"),
            {"toggle_translation": True},
            ("invalid",),
        ),
        (
            "Show the words, and set that other thing too",
            choices(captions="on", unclear="yes"),
            {"toggle_captions": True},
            ("unclear",),
        ),
        (
            "I need my mic and the other speaker picked up",
            choices(talk="on", listen="on", capture="both"),
            {"toggle_talk": True, "toggle_listen": True},
            (),
        ),
    ],
)
async def test_model_goals_are_end_states(monkeypatch, text, answer, expected, omissions):
    wire(monkeypatch, lambda _: native(answer))
    owner = DecisionOwner(lambda: CATALOG, lambda: [route("or", decision.DeciderDecisions("one"))])
    try:
        result = await owner.interpret(text)
        assert result.status == "accepted" and result.route == "or"
        assert {g.intent: g.argument for g in result.settings.goals} == expected
        assert result.settings.omissions == omissions
    finally:
        await owner.close()


@pytest.mark.parametrize(
    "interrupt",
    ["prepare_timeout", "request_timeout", "cancel", "supersede", "epoch_lost", "session_ended"],
)
async def test_revocation_does_not_wait_for_resistant_transport_or_authorize_a_new_stage(
    monkeypatch, interrupt
):
    entered, release, cleaned = asyncio.Event(), asyncio.Event(), asyncio.Event()
    dispatched = []
    outcomes = []

    async def slow():
        entered.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            await release.wait()
        cleaned.set()

    async def prepare():
        if interrupt == "prepare_timeout":
            await slow()
        return decision.DeciderDecisions("slow")

    async def handle(req):
        dispatched.append(req.url.host)
        if req.headers["authorization"] == "Bearer slow":
            await slow()
        return native(choices(status="yes"))

    wire(monkeypatch, handle)
    native_turn = VoiceInputIdentity("old-session", 1, 1)
    fresh = VoiceInputIdentity("old-session", 1, 2)
    route_timeout = interrupt in ("prepare_timeout", "request_timeout")
    owner = DecisionOwner(
        lambda: CATALOG,
        lambda: [
            DecisionRoute("slow", prepare, 0.04 if route_timeout else 2.0),
            route("fast", decision.DeciderDecisions("fast")),
        ],
        observe=outcomes.append,
    )

    async def waitfor(predicate):
        async with asyncio.timeout(1):
            while not predicate():
                await asyncio.sleep(0.001)

    def admit(turn):
        owner.input_event(VoiceInputEvent("admitted", turn, 1, 1))

    try:
        admit(native_turn)
        owner.capture_outcome(
            VoiceCommandOutcome(
                "transcript_ready", native_turn, text="unambiguously ask for status"
            )
        )
        await asyncio.wait_for(entered.wait(), 1)
        if route_timeout:
            await waitfor(lambda: bool(outcomes))
            assert (
                outcomes[0].result.route == "fast"
                and outcomes[0].result.settings.goals[0].intent is Intent.STATUS
            )
        else:
            if interrupt == "supersede":
                admit(fresh)
            elif interrupt == "session_ended":
                owner.session_ended(native_turn.session)
            else:
                owner.input_event(
                    VoiceInputEvent(
                        "lost" if interrupt == "epoch_lost" else "cancelled",
                        (
                            VoiceInputIdentity(native_turn.session, 1, 0)
                            if interrupt == "epoch_lost"
                            else native_turn
                        ),
                        4,
                        4,
                    )
                )
            assert (
                len(outcomes) == 1
                and outcomes[0].result.status is DecisionStatus.CANCELLED
                and outcomes[0].identity == native_turn
            )
        assert not cleaned.is_set()
        release.set()
        await asyncio.wait_for(cleaned.wait(), 1)
        await owner.close()
        assert len(outcomes) == 1
        assert len(dispatched) == (2 if interrupt == "request_timeout" else 1)
        assert "unambiguously" not in str(owner.last) and "settings" not in owner.last
    finally:
        release.set()
        await owner.close()


@pytest.mark.parametrize(
    "loss, reason",
    [
        ("tracking", "input_lost"),
        ("pipe_eof", "input_lost"),
        ("disabled", "input_retired"),
        ("hand_changed", "input_retired"),
    ],
)
async def test_the_native_authority_learns_why_its_input_ended(loss, reason):
    changes = []
    owner = DecisionOwner(
        lambda: CATALOG, lambda: [], native_authority=lambda *change: changes.append(change)
    )
    turn = VoiceInputIdentity("session", 1, 1)
    owner.input_event(VoiceInputEvent("admitted", turn, 1, 1))
    owner.input_event(VoiceInputEvent("lost", VoiceInputIdentity("session", 1, 0), 2, 2, loss))
    assert [change[0] for change in changes] == [turn, None]
    assert changes[-1][1] == reason
    await owner.close()


async def test_total_budget_returns_before_late_wire_without_authorizing_fallback(monkeypatch):
    blocked = asyncio.Event()
    cancelled = asyncio.Event()
    calls = []

    async def handle(request):
        calls.append(str(request.url))
        try:
            await blocked.wait()
        except asyncio.CancelledError:
            cancelled.set()
            await blocked.wait()
        return native(choices(status="yes"))

    wire(monkeypatch, handle)
    owner = DecisionOwner(
        lambda: CATALOG,
        lambda: [
            route("first", decision.DeciderDecisions("a")),
            route("second", decision.DeciderDecisions("b")),
        ],
        budget=0.05,
    )
    try:
        result = await asyncio.wait_for(
            owner.interpret("What settings am I using right now?"), 0.75
        )
        await asyncio.wait_for(cancelled.wait(), 0.5)
        assert (
            result.status == "unavailable"
            and result.reason == "deadline"
            and result.settings is None
        )
        fresh = await owner.interpret("전체 꺼 줘")
        assert fresh.status == "accepted" and fresh.route == "local"
        assert not blocked.is_set()
    finally:
        blocked.set()
        await owner.close()
    assert calls == [decision.DECIDER_ENDPOINT]


async def test_native_epoch_loss_after_concrete_capture_publication_does_not_authorize_late_model(
    tmp_path, monkeypatch
):
    from puripuly_heart.core.voice_input.runtime import VoiceInputRuntime
    from tests.core.test_voice_command_capture import Rig, until

    old, outcomes = [], []
    entered, release = asyncio.Event(), asyncio.Event()

    async def handle(request):
        old.append(str(request.url))
        entered.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            await release.wait()
        return native(choices(captions="off"))

    wire(monkeypatch, handle)
    owner = DecisionOwner(
        lambda: CATALOG,
        lambda: [route("or", decision.DeciderDecisions("native"))],
        observe=outcomes.append,
    )
    rig = Rig(tmp_path, monkeypatch)
    native_runtime = VoiceInputRuntime(capture=rig.capture, decisions=owner)
    rig.native.sink = native_runtime._handoff

    def outcome(event):
        rig.outcomes.append(event)
        owner.capture_outcome(event)

    rig.capture.observe = outcome
    try:
        rig.prepare.set()
        rig.send("candidate")
        rig.send("admitted")
        await until(lambda: rig.kinds() == ["capture_ready"] and rig.sessions)
        await asyncio.wait_for(rig.devices[0].put(0.25).wait(), 1)
        await until(lambda: rig.sessions[0].writes)
        rig.send("released")
        await asyncio.wait_for(rig.sessions[0].sealed.wait(), 1)
        rig.sessions[0].finish("Could you hide the captions over my view?")
        await asyncio.wait_for(entered.wait(), 1)
        assert rig.outcomes[-1].text == "Could you hide the captions over my view?"
        rig.turn = 0
        rig.send("lost", reason="tracking")
        assert [(o.result.status, o.result.reason) for o in outcomes] == [
            ("cancelled", "input_lost")
        ]
        assert "captions" not in json.dumps(native_runtime.status()).lower()
        assert not rig.providers.normal_events
    finally:
        release.set()
        await owner.close()
        await rig.close()
    assert old == [decision.DECIDER_ENDPOINT] and len(outcomes) == 1


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("mention", "rejected"),
        ("malformed", "rejected"),
        ("apply", "accepted"),
    ],
)
async def test_on_time_terminal_result_settles_while_owned_client_close_is_held(
    monkeypatch, kind, expected
):
    entered, release, closed = asyncio.Event(), asyncio.Event(), asyncio.Event()
    calls = []

    async def handle(req):
        calls.append(req.url.host)
        return native({} if kind == "malformed" else choices(scope=kind, status="yes"))

    class HeldClose(httpx.MockTransport):
        async def aclose(self):
            entered.set()
            await release.wait()
            await super().aclose()
            closed.set()

    async def client():
        return httpx.AsyncClient(transport=HeldClose(handle))

    monkeypatch.setattr(decision, "open_client", client)
    owner = DecisionOwner(
        lambda: CATALOG,
        lambda: [route("first", decision.DeciderDecisions("first"), 0.05)],
        budget=0.1,
    )
    try:
        result = await asyncio.wait_for(owner.interpret("What settings am I using right now?"), 0.5)
        assert result.status == expected and result.route == "first"
        await asyncio.wait_for(entered.wait(), 0.5)
        draining = asyncio.create_task(owner.close())
        await asyncio.sleep(0.12)
        assert not draining.done() and not closed.is_set()
        release.set()
        await asyncio.wait_for(draining, 0.5)
        assert closed.is_set()
        assert calls == ["openrouter.ai"]
    finally:
        release.set()
        await owner.close()


@pytest.mark.parametrize("certificate", [True, False])
async def test_wrapped_tls_verification_is_not_a_transient_network_timeout(
    monkeypatch, certificate
):
    async def handle(req):
        if certificate:
            raise httpx.ConnectError("connection refused") from ssl.SSLCertVerificationError(
                "untrusted certificate"
            )
        raise httpx.ReadTimeout("timeout")

    wire(monkeypatch, handle)
    owner = DecisionOwner(
        lambda: CATALOG, lambda: [route("primary", decision.DeciderDecisions("one"))]
    )
    try:
        result = await owner.interpret("What settings am I using right now?")
        assert result.status == "unavailable"
        assert result.reason == (
            "check_network_configuration" if certificate else "temporary_provider_failure"
        )
    finally:
        await owner.close()


@pytest.mark.parametrize(
    "echo",
    [
        decision.DECIDER_MODEL,
        "perplexity/pplx-decider-v1.3-20261112:free",
        "perplexity/pplx-decider-v1.3-20261112",
    ],
)
@pytest.mark.parametrize(
    ("usage", "free"),
    [
        ({"cost": 0}, True),
        ({"cost": 0.0}, True),
        ({"cost": 0.05}, False),
        (None, False),
        ({}, False),
        ({"cost": "0"}, False),
        ({"cost": False}, False),
    ],
)
async def test_decider_requires_free_route_evidence(monkeypatch, echo, usage, free):
    calls = []

    async def handle(req):
        body = json.loads(req.content)
        assert str(req.url) == decision.DECIDER_ENDPOINT and body["model"] == decision.DECIDER_MODEL
        calls.append(tuple(body["questions"]))
        data = native(choices(status="yes")).json()
        data["model"] = echo
        if usage is None:
            data.pop("usage")
        else:
            data["usage"] = usage
        return httpx.Response(200, json=data)

    wire(monkeypatch, handle)
    owner = DecisionOwner(lambda: CATALOG, lambda: [route("or", decision.DeciderDecisions("test"))])
    try:
        result = await owner.interpret("What settings am I using right now?")
        assert result.status == ("accepted" if free else "unavailable")
        assert (result.settings is not None) == free
        assert len(calls) == 1
    finally:
        await owner.close()
