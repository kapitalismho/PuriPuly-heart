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
    decode_plan,
)
from puripuly_heart.core.voice_input.decision_owner import DecisionOwner, DecisionRoute
from puripuly_heart.providers import decision

CATALOG = DecisionContext(
    (CatalogSlot(1, "山", 21), CatalogSlot(2, "주말", 32), CatalogSlot(3, "Evening", 56))
)


def row(intent, argument):
    return {"intent": intent, "argument": argument}


@pytest.mark.parametrize(
    "blocks",
    [
        [],
        [[]],
        [[row("status", None)]] * 6,
        [[row("status", None), row("toggle_talk", True)]],
        [[row("set_lang_both", "ko"), row("set_peer_auto", None)]],
        [[row("apply_preset", 1), row("set_self_dst2", None)]],
        [
            [
                row("toggle_all", dict(talk=False, listen="keep", translation=True, captions=True)),
                row("toggle_talk", True),
            ]
        ],
        [[row("status", None)], [row("set_lang_both", "zh")]],
        [[row("set_lang_both", "zh-CN")], [row("shutdown", None)]],
        [[row("toggle_talk", 1)]],
        [[row("set_peer_auto", False)]],
        [[row("set_self_dst2", "disabled")]],
        [[row("apply_preset", True)]],
        [[row("apply_preset", 4)]],
        [[row("apply_preset", "주말")]],
        [[row("toggle_all", dict.fromkeys(("talk", "listen", "captions", "translation"), "keep"))]],
        [[row("toggle_all", dict(talk=True, listen=False, captions=False))]],
        [[{**row("status", None), "confidence": 1}]],
    ],
)
def test_bad_tail_operand_or_conflicting_open_block_rejects_whole_plan(blocks):
    with pytest.raises(RejectedDecision):
        decode_plan({"blocks": blocks}, CATALOG)


def test_bound_occurrences_preserve_repeat_order_origin_and_slot_revision():
    plan = decode_plan(
        {
            "blocks": [
                [row("apply_preset", 2)],
                [row("set_lang_both", "zh-TW"), row("set_self_dst2", None)],
                [row("set_lang_both", "zh-TW")],
                [row("status", None)],
            ]
        },
        CATALOG,
    )
    assert plan.blocks[0][0].argument == PresetRef(2, 32)
    assert plan.blocks[1][0] == plan.blocks[2][0]
    assert plan.blocks[1][0].intent is Intent.SET_LANG_BOTH
    assert plan.blocks[1][1].argument is None
    assert plan.blocks[-1][0].intent is Intent.STATUS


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


def google(obj):
    return httpx.Response(
        200,
        json={
            "candidates": [
                {"finishReason": "STOP", "content": {"parts": [{"text": json.dumps(obj)}]}}
            ]
        },
    )


def test_native_answers_preserve_actual_bound_effects(monkeypatch):
    text = "주말 프리셋, 그 다음 대화 언어를 일본어로 바꾸고 전부 켜되 듣기는 끄고 말하기는 그대로. 마지막은 상태."
    seen = []
    replies = [
        {"scope": "complete", "n": "4", "first": "preset_2", "last": "status"},
        {"check": "agree", "e2": "both", "e3": "all", "gaps": "NON"},
        {
            "e2_lang": "ja",
            "e3_talk": "keep",
            "e3_listen": "off",
            "e3_translation": "on",
            "e3_captions": "on",
        },
        {"audit": "clear"},
    ]

    async def handle(request):
        data = json.loads(request.content)
        i = len(seen)
        assert str(request.url) == decision.DECIDER_ENDPOINT
        assert data["model"] == decision.DECIDER_MODEL and data["provider"] == {
            "only": ["perplexity"],
            "allow_fallbacks": False,
        }
        assert data["user"] == "managed-attribution" and "managed-attribution" not in data["state"]
        assert (
            request.headers["authorization"] == "Bearer synthetic"
            and "synthetic" not in data["state"]
        )
        assert request.headers["http-referer"] == "https://github.com/kapitalismho/PuriPuly-heart"
        assert request.headers["x-openrouter-title"] == "PuriPuly <3"
        assert set(data["questions"]) == set(replies[i])
        state = data["state"]
        seen.append(state)
        assert text in state and "주말" in state and "Evening" in state
        if i == 1:
            assert json.loads(state.split("Actual endpoints/count/scope: ")[1]) == replies[0]
        if i == 2:
            assert (
                json.loads(state.split("Actual middle, gaps and endpoint bindings: ")[1])
                == replies[1]
            )
            assert data["questions"]["e2_lang"]["criteria"].keys() == SUPPORTED_LANGUAGES.keys() | {
                "unbound"
            }
        if i == 3:
            assert json.loads(state.split("order open within each block): ")[1]) == [
                ["apply preset slot 2"],
                [
                    "my primary translation target and partner manual input language=ja",
                    "ALL(talk=keep,listen=off,translation=on,captions=on)",
                ],
                ["read current preset, languages and runtime"],
            ]
        return native(replies[i])

    wire(monkeypatch, handle)

    async def run():
        owner = DecisionOwner(
            lambda: CATALOG,
            lambda: [route("or", decision.DeciderDecisions("synthetic", "managed-attribution"))],
        )
        try:
            result = await owner.interpret(text)
            assert result.status is DecisionStatus.ACCEPTED
            assert result.plan.blocks[0][0].argument == PresetRef(2, 32)
            assert result.plan.blocks[1][1].argument == AllPatch("keep", False, True, True)
            assert len(seen) == 4
        finally:
            await owner.close()

    asyncio.run(run())


@pytest.mark.parametrize(
    ("replies", "expected"),
    [
        (
            [
                {"scope": "complete", "n": "1", "first": "peer", "last": "peer"},
                {"e1_lang": "zh-CN"},
                {"audit": "clear"},
            ],
            "accepted",
        ),
        (
            [
                {"scope": "complete", "n": "1", "first": "status", "last": "status"},
                {"audit": "veto"},
            ],
            "rejected",
        ),
        ([{"scope": "complete", "n": "overflow", "first": "status", "last": "status"}], "rejected"),
        ([{"scope": "mixed_scope", "n": "1", "first": "status", "last": "status"}], "rejected"),
        ([{"scope": "complete", "n": "1", "first": "talk_on", "last": "talk_off"}], "rejected"),
        (
            [
                {"scope": "complete", "n": "2", "first": "talk_on", "last": "talk_off"},
                {"check": "agree", "gaps": "O"},
            ],
            "rejected",
        ),
        (
            [
                {"scope": "complete", "n": "3", "first": "talk_on", "last": "status"},
                {"check": "veto", "e2": "peer_auto", "gaps": "NN"},
            ],
            "rejected",
        ),
        ([{"scope": "complete", "n": "1", "first": "invalid", "last": "invalid"}], "rejected"),
        ([{"scope": "complete", "n": "1", "first": "status"}], "rejected"),
    ],
)
async def test_semantic_and_invalid_native_results_do_not_poll_another_model(
    monkeypatch, replies, expected
):
    seen = []

    async def handle(request):
        assert str(request.url) == decision.DECIDER_ENDPOINT
        seen.append(json.loads(request.content)["questions"])
        return native(replies[len(seen) - 1])

    wire(monkeypatch, handle)
    owner = DecisionOwner(
        lambda: CATALOG,
        lambda: [
            route("or", decision.DeciderDecisions("native-key")),
            route("last", decision.StructuredPlanClassifier("last-key")),
        ],
    )
    result = await owner.interpret("请把对方的语言设成简体中文")
    assert result.status == expected and len(seen) == len(replies)
    assert (result.plan is not None) == (expected == "accepted")
    await owner.close()


@pytest.mark.parametrize(
    ("code", "payload", "expected", "names"),
    [
        (200, {"blocks": []}, "rejected", ["google"]),
        (
            200,
            {"blocks": [[row("status", None), row("set_peer_auto", None)]]},
            "rejected",
            ["google"],
        ),
        (
            200,
            {"blocks": [[row("set_self_target", "ru")], [row("status", None)]]},
            "accepted",
            ["google"],
        ),
        (403, None, "unavailable", ["google"]),
        (501, None, "unavailable", ["google"]),
        (503, None, "accepted", ["google", "ends", "audit"]),
        (429, None, "accepted", ["google", "ends", "audit"]),
    ],
)
async def test_primary_result_or_transient_fallback_uses_real_adapter_envelopes(
    monkeypatch, code, payload, expected, names
):
    calls = []

    async def handle(req):
        if req.url.host == "generativelanguage.googleapis.com":
            calls.append("google")
            assert req.headers["x-goog-api-key"] == "g"
            return google(payload) if code == 200 else httpx.Response(code)
        if "scope" in json.loads(req.content)["questions"]:
            calls.append("ends")
            return native({"scope": "complete", "n": "1", "first": "status", "last": "status"})
        calls.append("audit")
        return native({"audit": "clear"})

    wire(monkeypatch, handle)
    owner = DecisionOwner(
        lambda: CATALOG,
        lambda: [
            route("gemini", decision.StructuredPlanClassifier("g")),
            route("or", decision.DeciderDecisions("o")),
        ],
    )
    result = await owner.interpret("Какой сейчас статус?")
    assert result.status == expected and calls == names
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
        if req.url.host == "openrouter.ai":
            await slow()
            return native({"scope": "complete", "n": "1", "first": "talk_on", "last": "talk_on"})
        return google({"blocks": [[row("status", None)]]})

    wire(monkeypatch, handle)
    native_turn = VoiceInputIdentity("old-session", 1, 1)
    fresh = VoiceInputIdentity("old-session", 1, 2)
    route_timeout = interrupt in ("prepare_timeout", "request_timeout")
    owner = DecisionOwner(
        lambda: CATALOG,
        lambda: [
            DecisionRoute("slow", prepare, 0.04 if route_timeout else 2.0),
            route("fast", decision.StructuredPlanClassifier("g")),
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
                and outcomes[0].result.plan.blocks[0][0].intent is Intent.STATUS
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
        assert dispatched.count("openrouter.ai") == (0 if interrupt == "prepare_timeout" else 1)
        assert "unambiguously" not in str(owner.last) and "plan" not in owner.last
    finally:
        release.set()
        await owner.close()


@pytest.mark.parametrize("n", [5, 6])
async def test_corrected_five_survivors_are_not_six_genuine_actions(monkeypatch, n):
    source = (
        "Talk on then repeat it, then captions on, then listen off, then my output French … no, Russian."
        if n == 5
        else "Talk on then repeat it, then captions on, then listen off, then my output French then my output Russian."
    )
    answers = [
        {
            "scope": "complete",
            "n": str(n) if n == 5 else "overflow",
            "first": "talk_on",
            "last": "self",
        },
        {
            "check": "agree",
            "e2": "talk_on",
            "e3": "captions_on",
            "e4": "listen_off",
            "gaps": "NNNN",
            "e5_lang": "ru",
        },
        {"audit": "clear"},
    ]
    sent = []

    async def handle(request):
        data = json.loads(request.content)
        sent.append(data)
        return native(answers[len(sent) - 1])

    wire(monkeypatch, handle)
    owner = DecisionOwner(
        lambda: CATALOG, lambda: [route("or", decision.DeciderDecisions("synthetic"))]
    )
    result = await owner.interpret(source)
    await owner.close()
    if n == 6:
        assert result.status == "rejected" and result.plan is None and len(sent) == 1
    else:
        assert [(b[0].intent.value, b[0].argument) for b in result.plan.blocks] == [
            ("toggle_talk", True),
            ("toggle_talk", True),
            ("toggle_captions", True),
            ("toggle_listen", False),
            ("set_self_target", "ru"),
        ]
        assert len(sent) == 3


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
        return native({"scope": "complete", "n": "1", "first": "status", "last": "status"})

    wire(monkeypatch, handle)
    owner = DecisionOwner(
        lambda: CATALOG,
        lambda: [
            route("first", decision.DeciderDecisions("a")),
            route("second", decision.StructuredPlanClassifier("b")),
        ],
        budget=0.05,
    )
    try:
        result = await asyncio.wait_for(owner.interpret("Status"), 0.75)
        await asyncio.wait_for(cancelled.wait(), 0.5)
        assert (
            result.status == "unavailable" and result.reason == "deadline" and result.plan is None
        )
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
        return native(
            {"scope": "complete", "n": "1", "first": "captions_off", "last": "captions_off"}
        )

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
        rig.sessions[0].finish("Disable captions please")
        await asyncio.wait_for(entered.wait(), 1)
        assert rig.outcomes[-1].text == "Disable captions please"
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
        ("audit_veto", "rejected"),
        ("malformed_ends", "rejected"),
        ("structured_none", "rejected"),
        ("malformed_structured", "rejected"),
        ("accepted", "accepted"),
    ],
)
async def test_on_time_terminal_result_settles_while_owned_client_close_is_held(
    monkeypatch, kind, expected
):
    entered, release, closed = asyncio.Event(), asyncio.Event(), asyncio.Event()
    calls = []
    native_route = kind in {"audit_veto", "malformed_ends"}

    async def handle(req):
        calls.append(req.url.host)
        if native_route:
            if kind == "malformed_ends":
                return native({"scope": "complete"})
            if len(calls) == 1:
                return native({"scope": "complete", "n": "1", "first": "status", "last": "status"})
            return native({"audit": "veto"})
        if kind == "malformed_structured":
            return google({"blocks": [[row("toggle_talk", "yes")]]})
        return google({"blocks": [[row("status", None)]] if kind == "accepted" else []})

    class HeldClose(httpx.MockTransport):
        async def aclose(self):
            entered.set()
            await release.wait()
            await super().aclose()
            closed.set()

    async def client():
        return httpx.AsyncClient(transport=HeldClose(handle))

    monkeypatch.setattr(decision, "open_client", client)
    adapter = (
        decision.DeciderDecisions("first")
        if native_route
        else decision.StructuredPlanClassifier("first")
    )
    owner = DecisionOwner(
        lambda: CATALOG,
        lambda: [
            route("first", adapter, 0.05),
            route("downstream", decision.StructuredPlanClassifier("never")),
        ],
        budget=0.1,
    )
    try:
        result = await asyncio.wait_for(owner.interpret("Check status"), 0.5)
        assert result.status == expected and result.route == "first"
        await asyncio.wait_for(entered.wait(), 0.5)
        draining = asyncio.create_task(owner.close())
        await asyncio.sleep(0.12)
        assert not draining.done() and not closed.is_set()
        release.set()
        await asyncio.wait_for(draining, 0.5)
        assert closed.is_set()
        assert calls == (
            ["openrouter.ai"] * (2 if kind == "audit_veto" else 1)
            if native_route
            else ["generativelanguage.googleapis.com"]
        )
    finally:
        release.set()
        await owner.close()


@pytest.mark.parametrize("certificate", [True, False])
async def test_wrapped_tls_verification_is_not_a_transient_network_timeout(
    monkeypatch, certificate
):
    dispatched = []

    async def handle(req):
        dispatched.append(req.url.host)
        if req.url.host == "generativelanguage.googleapis.com":
            if certificate:
                raise httpx.ConnectError("connection refused") from ssl.SSLCertVerificationError(
                    "untrusted certificate"
                )
            raise httpx.ReadTimeout("timeout")
        body = json.loads(req.content)
        return native(
            {"scope": "complete", "n": "1", "first": "status", "last": "status"}
            if "scope" in body["questions"]
            else {"audit": "clear"}
        )

    wire(monkeypatch, handle)
    owner = DecisionOwner(
        lambda: CATALOG,
        lambda: [
            route("gemini", decision.StructuredPlanClassifier("one")),
            route("or", decision.DeciderDecisions("two")),
        ],
    )
    try:
        result = await owner.interpret("What is my status?")
        assert result.status == ("unavailable" if certificate else "accepted")
        assert dispatched == ["generativelanguage.googleapis.com"] + (
            [] if certificate else ["openrouter.ai"] * 2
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
async def test_decider_stages_require_free_route_evidence(monkeypatch, echo, usage, free):
    calls = []

    async def handle(req):
        body = json.loads(req.content)
        assert str(req.url) == decision.DECIDER_ENDPOINT and body["model"] == decision.DECIDER_MODEL
        calls.append(tuple(body["questions"]))
        data = native(
            {"scope": "complete", "n": "1", "first": "status", "last": "status"}
            if len(calls) == 1
            else {"audit": "clear"}
        ).json()
        data["model"] = echo
        if usage is None:
            data.pop("usage")
        else:
            data["usage"] = usage
        return httpx.Response(200, json=data)

    wire(monkeypatch, handle)
    owner = DecisionOwner(
        lambda: CATALOG,
        lambda: [
            route("or", decision.DeciderDecisions("test")),
            route("other", decision.StructuredPlanClassifier("never")),
        ],
    )
    try:
        result = await owner.interpret("Status please")
        assert (
            result.status == ("accepted" if free else "unavailable")
            and (result.plan is not None) == free
        )
        if free:
            assert calls[-1] == ("audit",) and len(calls) == 2
        else:
            assert len(calls) == 1 and result.reason == "classifier_route_mismatch"
    finally:
        await owner.close()
