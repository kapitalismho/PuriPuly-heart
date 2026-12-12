from __future__ import annotations

import asyncio
import inspect
from contextvars import Context
from dataclasses import replace
from types import SimpleNamespace
from uuid import uuid4

import flet as ft
import pytest
from flet.messaging.session import Session

from puripuly_heart.app.ports.agent_chat import (
    AgentChatSnapshot,
    AgentMessage,
    AgentPresentation,
    AgentReportOffer,
    AgentSecureEntryRequest,
    AgentSetupAction,
    AgentToolResult,
    AgentTurnResult,
)
from puripuly_heart.core.conversation_history import ConversationHistory
from puripuly_heart.core.readings import ReadingAnnotation, ReadingService, ReadingSpan
from puripuly_heart.domain.events import (
    SelfTurnPresentation,
    SelfTurnTargetPresentation,
    UIEvent,
    UIEventType,
)
from puripuly_heart.domain.models import Translation
from puripuly_heart.ui import motion
from puripuly_heart.ui.fonts import font_for_language
from puripuly_heart.ui.i18n import get_locale, provider_label, set_locale
from puripuly_heart.ui.presentation_adapter import FletUiPresentationAdapter
from puripuly_heart.ui.views import agent_chat
from puripuly_heart.ui.views.agent_chat import AgentChatHooks, AgentChatView
from tests.helpers.flet_page import attach_dummy_page
from tests.ui.test_motion import Mount


@pytest.fixture(autouse=True)
def korean():
    previous = get_locale()
    set_locale("ko")
    yield
    set_locale(previous)


class Owner:
    def __init__(self, snapshot: AgentChatSnapshot) -> None:
        self.snapshot = snapshot
        self.calls: list[tuple] = []
        self.observers = []

    def observe(self, callback):
        self.observers.append(callback)
        return lambda: self.observers.remove(callback)

    def publish(self, snapshot: AgentChatSnapshot) -> None:
        self.snapshot = snapshot
        for callback in tuple(self.observers):
            callback(snapshot)

    async def confirm(self, card_id, approved):
        self.calls.append(("confirm", card_id, approved))
        self.publish(replace(self.snapshot, confirmation=None))
        if approved:
            return {"status": "applied", "changes": {"stt.provider": "gemini_transcribe"}}
        return {"status": "declined"}

    def activate_setup_action(self, action_id):
        self.calls.append(("activate", action_id))
        return {"status": "opened"}

    def mark_setup_action_displayed(self, action_id):
        self.calls.append(("setup_displayed", action_id))
        return {"status": "displayed"}

    def mark_secure_entry_displayed(self, request_id):
        self.calls.append(("secure_displayed", request_id))
        return {"status": "displayed"}

    def mark_report_displayed(self, offer_id):
        self.calls.append(("report_displayed", offer_id))
        return {"status": "displayed"}

    async def submit_secure_entry(self, request_id, value):
        self.calls.append(("submit", request_id))
        assert value == "synthetic-key"
        return {"status": "failed", "request_id": request_id}

    def cancel_secure_entry(self, request_id):
        self.calls.append(("cancel_secure", request_id))
        return {"status": "cancelled"}

    async def send_report(self, offer_id):
        self.calls.append(("send_report", offer_id))
        return {"status": "sending"}

    def reject_report(self, offer_id):
        self.calls.append(("reject_report", offer_id))
        return {"status": "rejected"}

    async def send(self, text, *, diagnostic_id=None):
        self.calls.append(
            ("send", text) if diagnostic_id is None else ("send", text, diagnostic_id)
        )
        return AgentTurnResult("completed", "")

    def new_conversation(self):
        self.calls.append(("new",))


def snapshot(**fields) -> AgentChatSnapshot:
    base = AgentChatSnapshot(enabled=True, busy=False, phase="idle", messages=(), tool_results=())
    return replace(base, **fields)


def view_for(owner, **hooks):
    tasks = []

    def run_task(factory):
        assert inspect.iscoroutinefunction(factory)
        task = asyncio.get_running_loop().create_task(factory())
        tasks.append(task)
        return task

    view = AgentChatView(owner, AgentChatHooks(run_task=run_task, **hooks))
    view.did_mount()
    return view, tasks


def left(view):
    return view._switcher.content.content


def zone(panel):
    return panel.content.controls[1]


def back(panel):
    return panel.content.controls[0]


def texts(control):
    return [item.value for item in agent_chat._texts(control)]


@pytest.mark.asyncio
async def test_change_card_tap_approves_and_returns_home_with_result_line():
    card = {"id": "card-1", "changes": {"stt.provider": "gemini_transcribe"}}
    owner = Owner(snapshot(confirmation=card, confirmation_previous={"stt.provider": "deepgram"}))
    view, tasks = view_for(owner)
    assert texts(left(view))[1:] == ["음성 인식", "Deepgram", provider_label("gemini_transcribe")]
    zone(left(view)).on_click(None)
    await asyncio.gather(*tasks, return_exceptions=True)
    assert owner.calls == [("confirm", "card-1", True)]
    assert left(view) is view._home
    owner.publish(snapshot(messages=(AgentMessage("assistant", "바꿨어요."),)))
    status = [item for item in view._messages.controls if item.key == "status:0"]
    assert texts(status[0]) == ["음성 인식 바꿈"]


@pytest.mark.asyncio
async def test_successive_cards_require_distinct_clicks_and_reenable_after_completion():
    first_card = {
        "id": "card-1",
        "changes": {"stt.provider": "gemini_transcribe", "overlay.translation.enabled": False},
    }
    next_card = {"id": "card-2", "changes": {"peer_vad.speech_threshold": 0.35}}
    accepted = asyncio.Event()
    applied = asyncio.Event()
    staged = asyncio.Event()
    returned = asyncio.Event()

    class SequentialOwner(Owner):
        async def confirm(self, card_id, approved):
            self.calls.append(("confirm", card_id, approved))
            if card_id == first_card["id"]:
                self.publish(
                    snapshot(
                        busy=True,
                        phase="working",
                        active_tool=("manage_proposal", "settings"),
                    )
                )
                accepted.set()
                await applied.wait()
                self.publish(
                    snapshot(
                        confirmation=next_card,
                        confirmation_previous={"peer_vad.speech_threshold": 0.5},
                    )
                )
                staged.set()
                await returned.wait()
                return {"status": "applied", "changes": first_card["changes"]}
            self.publish(snapshot())
            return {"status": "applied", "changes": next_card["changes"]}

    owner = SequentialOwner(
        snapshot(
            confirmation=first_card,
            confirmation_previous={
                "stt.provider": "deepgram",
                "overlay.translation.enabled": True,
            },
        )
    )
    view, tasks = view_for(owner)
    first_tap = zone(left(view)).on_click
    first_back = back(left(view)).on_click
    assert owner.calls == []
    first_tap(None)
    first_tap(None)
    first_back(None)
    assert left(view) is not view._home
    assert zone(left(view)).on_click is None
    await asyncio.wait_for(accepted.wait(), 1)
    assert owner.calls == [("confirm", "card-1", True)]
    assert left(view) is view._home
    live = [item for item in view._messages.controls if item.key == "status:live"]
    assert texts(live[0]) == [agent_chat.t("agent_chat.status.change_settings.active")]
    applied.set()
    await asyncio.wait_for(staged.wait(), 1)
    assert left(view) is not view._home
    assert zone(left(view)).on_click is None
    returned.set()
    await asyncio.gather(*tasks)
    assert zone(left(view)).on_click is not None
    first_tap(None)
    first_back(None)
    await asyncio.gather(*tasks)
    assert owner.calls == [("confirm", "card-1", True)]
    next_tap = zone(left(view)).on_click
    next_back = back(left(view)).on_click
    next_tap(None)
    next_tap(None)
    next_back(None)
    await asyncio.gather(*tasks)
    assert owner.calls == [("confirm", "card-1", True), ("confirm", "card-2", True)]
    assert left(view) is view._home
    first_tap(None)
    next_tap(None)
    next_back(None)
    await asyncio.gather(*tasks)
    assert owner.calls == [("confirm", "card-1", True), ("confirm", "card-2", True)]


@pytest.mark.asyncio
async def test_change_back_declines_without_applying():
    owner = Owner(snapshot(confirmation={"id": "card-1", "changes": {"stt.provider": "deepgram"}}))
    view, tasks = view_for(owner)
    back(left(view)).on_click(None)
    await asyncio.gather(*tasks, return_exceptions=True)
    assert owner.calls == [("confirm", "card-1", False)]
    assert left(view) is view._home
    owner.publish(snapshot(messages=(AgentMessage("assistant", "알겠어요."),)))
    assert not any(item.key == "status:0" for item in view._messages.controls)


@pytest.mark.asyncio
async def test_api_key_card_opens_link_then_entry_failure_stays_correctable():
    request = AgentSecureEntryRequest(
        "secure-1", "deepgram", "task", 1, message_index=1, available=True, status="ready"
    )
    action = AgentSetupAction(
        "action-1",
        "deepgram.key_console",
        "deepgram",
        "key_console",
        1,
        message_index=1,
        available=True,
        status="available",
        secure_request_id="secure-1",
    )
    owner = Owner(snapshot(secure_entry_requests=(request,), setup_actions=(action,)))
    shown = []
    view, _ = view_for(owner, show_snackbar=lambda message, color: shown.append((message, color)))
    assert ("setup_displayed", "action-1") in owner.calls
    assert ("secure_displayed", "secure-1") in owner.calls
    zone(left(view)).on_click(None)
    assert ("activate", "action-1") in owner.calls
    field = agent_chat._children(zone(left(view)).content)[2]
    assert isinstance(field, ft.TextField) and field.password
    field.value = "synthetic-key"
    await field.on_blur(None)
    assert ("submit", "secure-1") in owner.calls
    assert shown and shown[-1][1] == ft.Colors.RED_400
    retry = agent_chat._children(zone(left(view)).content)[2]
    assert retry.border_color == agent_chat.COLOR_ERROR and not retry.disabled
    back(left(view)).on_click(None)
    assert left(view).content.controls[1].on_click is not None
    back(left(view)).on_click(None)
    assert ("cancel_secure", "secure-1") in owner.calls
    assert left(view) is view._home


@pytest.mark.asyncio
async def test_report_card_states(monkeypatch):
    opened = []
    monkeypatch.setattr(agent_chat.webbrowser, "open", opened.append)
    owner = Owner(snapshot(report_offers=(AgentReportOffer("support-1", 0, "offered"),)))
    view, tasks = view_for(owner)
    assert texts(left(view))[1:] == ["문제", "보고하기"]
    zone(left(view)).on_click(None)
    await asyncio.gather(*tasks, return_exceptions=True)
    assert ("send_report", "support-1") in owner.calls
    owner.publish(snapshot(report_offers=(AgentReportOffer("support-1", 0, "sending"),)))
    assert texts(left(view))[1:] == ["문제", "보내는 중"]
    assert zone(left(view)).on_click is None
    sent = AgentReportOffer("support-1", 0, "sent", ticket="PP-0123456789ABCDEF")
    owner.publish(snapshot(report_offers=(sent,)))
    assert texts(left(view))[1:] == ["PP-0123456789ABCDEF", "X DM으로 보내기"]
    zone(left(view)).on_click(None)
    assert opened == [agent_chat.X_CONTACT_URL]
    owner.publish(snapshot(report_offers=(AgentReportOffer("support-2", 0, "offered"),)))
    back(left(view)).on_click(None)
    assert ("reject_report", "support-2") in owner.calls


def test_card_hover_and_press_leave_the_switched_child_untouched():
    owner = Owner(snapshot(report_offers=(AgentReportOffer("support-1", 0, "offered"),)))
    view, _ = view_for(owner)
    switched = view._switcher.content
    before = (switched.content, switched.key, switched.scale, switched.opacity)
    zone(left(view)).on_hover(SimpleNamespace(data=True))
    assert left(view).scale == 1.02
    assert view._switcher.content is switched
    assert (switched.content, switched.key, switched.scale, switched.opacity) == before


def test_chat_transcript_is_one_continuous_selection():
    messages = (
        AgentMessage("user", "마이크가 안 돼"),
        AgentMessage("assistant", "입력 장치를 바꿨어. 이제 그대로 써봐."),
    )
    view, _ = view_for(Owner(snapshot(messages=messages)))

    def ancestors(control, target, path=()):
        if control is target:
            return path
        for child in agent_chat._children(control):
            found = ancestors(child, target, (*path, control))
            if found is not None:
                return found
        return None

    path = ancestors(view, view._messages)
    assert path is not None
    assert sum(isinstance(item, ft.SelectionArea) for item in path) == 1
    transcript = agent_chat._texts(view._messages)
    assert {"마이크가 안 돼", "입력 장치를 바꿨어.", "이제 그대로 써봐."} <= {
        item.value for item in transcript
    }
    assert not any(item.selectable for item in transcript)


def test_chat_preserves_history_while_provisional_reply_is_replaced_and_archived():
    prior = AgentMessage("assistant", "First sentence. Second sentence!")
    prompt = AgentMessage("user", "Next question")
    committed = AgentMessage("assistant", "Authoritative reply.")
    owner = Owner(snapshot(messages=(prior, prompt)))
    view, _ = view_for(owner)
    original = view._messages.controls[1]

    streaming = replace(
        owner.snapshot,
        busy=True,
        phase="responding",
        presentation=AgentPresentation(1, 1, ("Provisional reply.",)),
    )
    owner.publish(streaming)
    assert view._messages.controls[1] is original
    assert texts(view._messages.controls[-1]) == ["Provisional reply."]

    owner.publish(snapshot(messages=(prior, prompt, committed)))
    rows = view._messages.controls
    assert rows[1] is original
    assert texts(rows[1]) == ["First sentence.", "Second sentence!"]
    assert texts(rows[-1]) == ["Authoritative reply."]
    assert not any(row.key.startswith("assistant:live:") for row in rows)

    archived = tuple(replace(message, archived=True) for message in owner.snapshot.messages)
    owner.publish(snapshot(messages=(*archived, AgentMessage("notice", "새 대화로 시작했어요"))))
    rows = view._messages.controls
    assert [row.opacity for row in rows[:-1]] == [0.35] * 4
    assert texts(rows[1]) == ["First sentence.", "Second sentence!"]
    assert texts(rows[-2]) == ["Authoritative reply."]
    assert texts(rows[-1]) == [agent_chat.t("agent_chat.reset_line")]


@pytest.fixture
def timed_chat(monkeypatch):
    loop = asyncio.new_event_loop()
    page = SimpleNamespace(loop=loop)
    milliseconds = 0
    monkeypatch.setattr(loop, "time", lambda: milliseconds / 1000)
    mounted = []

    def make(owner, *, run_tasks=False, **hooks):
        if run_tasks:
            hooks["run_task"] = lambda factory: loop.create_task(factory())
        view = AgentChatView(owner, AgentChatHooks(**hooks))
        mount = Mount(monkeypatch, view, page)
        view.did_mount()
        mounted.append(view)
        return view, page, mount

    def advance(ms):
        nonlocal milliseconds
        loop.run_until_complete(asyncio.sleep(0))
        milliseconds += ms
        loop.run_until_complete(asyncio.sleep(0))

    yield make, advance
    for view in mounted:
        if view._mounted:
            view.will_unmount()
    loop.close()


def test_sentences_reveal_on_fixed_cadence_across_live_final_handoff(timed_chat, monkeypatch):
    make, advance = timed_chat
    prompt = AgentMessage("user", "Prompt")
    owner = Owner(snapshot(messages=(prompt,)))
    view, page, _ = make(owner)
    live = AgentPresentation(1, 1, ("Draft.", "Second."))
    owner.publish(replace(owner.snapshot, busy=True, phase="responding", presentation=live))
    reply = view._messages.controls[-1]
    (first,) = reply.content.controls
    mounted_bubble = Mount(monkeypatch, first, page)
    assert texts(reply) == ["Draft."]
    assert first.opacity == 0
    assert first.padding.top == 7

    advance(31)
    assert first.animate_opacity == ft.Animation(260, ft.AnimationCurve.EASE_OUT_CUBIC)
    assert first.opacity == 1
    assert first.padding.bottom == 7
    advance(118)
    assert texts(reply) == ["Draft."]
    final = AgentMessage("assistant", "Authoritative. Second. Third.")
    owner.publish(snapshot(messages=(prompt, final), presentation=replace(live, completed=True)))
    assert view._messages.controls[-1] is reply
    assert reply.content.controls[0] is first
    assert texts(reply) == ["Authoritative."]
    assert first.opacity == 1

    advance(1)
    assert texts(reply) == ["Authoritative.", "Second."]
    advance(149)
    assert texts(reply) == ["Authoritative.", "Second."]
    advance(1)
    assert texts(reply) == ["Authoritative.", "Second.", "Third."]
    assert reply.content.controls[0] is first
    assert mounted_bubble.updates == 1


def test_replaced_and_cancelled_responses_cannot_reveal_stale_sentences(timed_chat, monkeypatch):
    make, advance = timed_chat
    owner = Owner(snapshot())
    view, page, _ = make(owner)
    prompt = AgentMessage("user", "First prompt")
    owner.publish(snapshot(messages=(prompt,)))
    user_bubble = view._messages.controls[-1]
    Mount(monkeypatch, user_bubble, page)
    assert texts(user_bubble) == ["First prompt"]
    assert user_bubble.opacity == 0
    advance(31)
    assert user_bubble.animate_opacity.duration == 220

    first = AgentPresentation(1, 1, ("Repeated.", "Obsolete."))
    owner.publish(replace(owner.snapshot, presentation=first))
    first_row = view._messages.controls[-1]
    advance(80)
    replacement = AgentPresentation(1, 2, ("Repeated.", "Cancelled."))
    owner.publish(replace(owner.snapshot, presentation=replacement))
    replacement_row = view._messages.controls[-1]
    assert replacement_row is not first_row
    assert texts(replacement_row) == texts(first_row) == ["Repeated."]

    advance(80)
    owner.publish(replace(owner.snapshot, presentation=None))
    advance(500)
    assert view._messages.controls[-1] is user_bubble
    assert texts(first_row) == ["Repeated."]
    assert texts(replacement_row) == ["Repeated."]


def test_spaced_arrival_is_immediate_and_new_submission_retires_previous_queue(timed_chat):
    make, advance = timed_chat
    owner = Owner(snapshot())
    view, _, _ = make(owner)
    prompt = AgentMessage("user", "Prompt")
    owner.publish(snapshot(messages=(prompt,)))
    live = AgentPresentation(1, 1, ("Repeated.",))
    owner.publish(replace(owner.snapshot, presentation=live))
    first = view._messages.controls[-1]
    advance(200)
    live = replace(live, sentences=("Repeated.", "Spaced."))
    owner.publish(replace(owner.snapshot, presentation=live))
    assert texts(first) == ["Repeated.", "Spaced."]

    reply = AgentMessage("assistant", "Repeated. Spaced. Pending.")
    owner.publish(snapshot(messages=(prompt, reply)))
    assert texts(first) == ["Repeated.", "Spaced."]
    next_prompt = AgentMessage("user", "Next prompt")
    owner.publish(snapshot(messages=(prompt, reply, next_prompt)))
    assert texts(first) == ["Repeated.", "Spaced.", "Pending."]
    assert first.content.controls[-1].opacity == 1
    assert texts(view._messages.controls[-1]) == ["Next prompt"]
    new = AgentPresentation(2, 1, ("Repeated.",))
    owner.publish(replace(owner.snapshot, presentation=new))
    second = view._messages.controls[-1]
    assert second is not first
    assert texts(second) == ["Repeated."]


def test_automatic_responses_share_one_view_cadence_after_their_first_sentence(timed_chat):
    make, advance = timed_chat
    owner = Owner(snapshot())
    view, _, _ = make(owner)
    live = AgentPresentation(1, 1, ("First.", "Second.", "Third."))
    owner.publish(snapshot(presentation=live))
    first = view._messages.controls[-1]
    assert texts(first) == ["First."]

    advance(50)
    message = AgentMessage("assistant", " ".join(live.sentences))
    owner.publish(snapshot(messages=(message,), presentation=replace(live, completed=True)))
    advance(10)
    follow_up = AgentPresentation(2, 1, ("Follow-up.", "Another."))
    owner.publish(snapshot(messages=(message,), presentation=follow_up))
    second = view._messages.controls[-1]
    assert texts(second) == ["Follow-up."]

    advance(149)
    assert texts(first) == ["First."]
    advance(1)
    assert texts(first) == ["First.", "Second."]
    assert texts(second) == ["Follow-up."]
    advance(150)
    assert texts(first) == ["First.", "Second.", "Third."]
    assert texts(second) == ["Follow-up."]
    advance(149)
    assert texts(second) == ["Follow-up."]
    advance(1)
    assert texts(second) == ["Follow-up.", "Another."]


def test_chat_tab_leave_retires_queue_and_remount_hydrates_without_replay(timed_chat):
    make, advance = timed_chat
    owner = Owner(snapshot())
    view, _, _ = make(owner)
    live = AgentPresentation(1, 1, ("Immediate.", "Pending."))
    owner.publish(replace(owner.snapshot, presentation=live))
    reply = view._messages.controls[-1]
    assert texts(reply) == ["Immediate."]
    view.will_unmount()
    advance(500)
    assert texts(reply) == ["Immediate."]

    owner.publish(
        replace(owner.snapshot, presentation=replace(live, sentences=(*live.sentences, "New.")))
    )
    view.did_mount()
    assert view._messages.controls[-1] is reply
    assert texts(reply) == ["Immediate.", "Pending.", "New."]
    assert all(bubble.opacity == 1 for bubble in reply.content.controls)
    advance(500)
    assert texts(reply) == ["Immediate.", "Pending.", "New."]


class Dictation:
    def __init__(self) -> None:
        self.callback = None
        self.restored = 0

    def observe(self, callback):
        self.callback = callback
        return lambda: setattr(self, "callback", None)

    def ensure_capture(self):
        return lambda: setattr(self, "restored", self.restored + 1)


@pytest.mark.asyncio
async def test_sending_from_the_input_keeps_it_focused(monkeypatch):
    owner = Owner(snapshot())
    view, tasks = view_for(owner)
    focus_calls = []

    async def focus(_self):
        focus_calls.append("focus")

    def run_task(func, *args):
        task = asyncio.get_running_loop().create_task(func(*args))
        tasks.append(task)
        return task

    monkeypatch.setattr(type(view._input), "focus", focus)
    attach_dummy_page(
        monkeypatch, view._input, SimpleNamespace(run_task=run_task, update=lambda *_: None)
    )
    view._input.value = "상대 목소리가 안 들려요"
    await view._submit()
    await asyncio.gather(*tasks)

    assert ("send", "상대 목소리가 안 들려요") in owner.calls
    assert view._input.value == ""
    assert focus_calls == ["focus"]


@pytest.mark.asyncio
async def test_voice_dictation_fills_input_and_stop_sends():
    owner = Owner(snapshot())
    dictation = Dictation()
    view, tasks = view_for(owner, dictation=dictation)
    view._voice_tile._on_click()
    assert view._voice_tile._label == "STOP"
    dictation.callback("u1", "마이크는 잘 되는데", True)
    dictation.callback("u2", "상대 목소리가", False)
    assert view._input.value == "마이크는 잘 되는데"
    dictation.callback("u2", "상대 목소리가 안 들려요", True)
    dictation.callback("u3", "아직 말하는", False)
    assert view._input.value == "마이크는 잘 되는데 상대 목소리가 안 들려요"
    view._voice_tile._on_click()
    await asyncio.gather(*tasks, return_exceptions=True)
    assert ("send", "마이크는 잘 되는데 상대 목소리가 안 들려요") in owner.calls
    assert dictation.restored == 1 and dictation.callback is None
    assert view._voice_tile._label == "VOICE"


@pytest.mark.asyncio
async def test_voice_accepts_independent_mic_finals_once_without_translation():
    from time import monotonic

    from puripuly_heart.core.audio.ownership import AudioSegmentIdentity
    from puripuly_heart.core.stt.backend import (
        STTProviderTurnIdentity,
        STTProviderTurnTerminal,
        STTRecognitionUnit,
    )
    from puripuly_heart.domain.recognition import RecognitionStreamIdentity, RecognitionUnitIdentity
    from puripuly_heart.ui.app import _AgentDictationSource
    from tests.helpers.fakes import RecordingOscQueue
    from tests.helpers.translation_owners import compose_translation_test_harness

    app = SimpleNamespace(
        conversation_history=ConversationHistory(), view_dashboard=SimpleNamespace(is_stt_on=True)
    )
    app.dictation_source = _AgentDictationSource(app)
    harness = compose_translation_test_harness(
        stt=None, llm=None, osc=RecordingOscQueue(), low_latency_mode=False, ui_queue_maxsize=32
    )
    harness.self_owner.mic_final_sink = FletUiPresentationAdapter(app).mic_final_sink
    view, tasks = view_for(Owner(snapshot()), dictation=app.dictation_source)
    stream = RecognitionStreamIdentity("self", 1, 2, "epoch", ("gemini_transcribe",))

    async def receive(index: int, *, at: float | None = None) -> None:
        await harness.self_owner.handle_recognition_unit(
            STTRecognitionUnit(
                RecognitionUnitIdentity(stream, uuid4(), index), "네", observed_at=at
            )
        )

    try:
        await harness.start()
        view._input.value = "기존"
        view._voice_tile._on_click()
        await harness.self_owner.submit_text("manual")
        await harness.self_owner.handle_stt_event(
            STTProviderTurnTerminal(
                STTProviderTurnIdentity(
                    AudioSegmentIdentity(1, 1, uuid4(), 1), "epoch", "turn", ("rolling_free",)
                ),
                "degraded",
                text="provisional",
                text_authority="degraded",
                failure_reason="provider_final_timeout",
                epoch_disposition="retire",
            )
        )
        await receive(1, at=monotonic() - 1)
        assert view._input.value == "기존"
        await receive(2)
        await receive(3)
        assert view._input.value == "기존 네 네"
        view._stop_dictation(send=False)
        await receive(4)
        assert view._input.value == "기존 네 네"
    finally:
        await asyncio.gather(*tasks, return_exceptions=True)
        await harness.stop()


async def receive_gemini_receipt_before_and_after_recording_start(self_owner):
    from time import monotonic

    from puripuly_heart.core.stt.backend import STTRecognitionUnit
    from puripuly_heart.domain.recognition import RecognitionStreamIdentity, RecognitionUnitIdentity

    stream = RecognitionStreamIdentity("self", 1, 2, "epoch", ("gemini_transcribe",))
    for i, (word, offset) in enumerate((("old", -1.0), (",current", 0.0)), 1):
        await self_owner.handle_recognition_unit(
            STTRecognitionUnit(
                RecognitionUnitIdentity(stream, uuid4(), i),
                word,
                observed_at=monotonic() + offset,
                estimated_last_speech_at=monotonic() - 2.0,
            )
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("low_latency", [False, True])
async def test_voice_filters_queued_gemini_receipts_across_recording_start(low_latency):
    from puripuly_heart.ui.app import _AgentDictationSource
    from tests.helpers.fakes import RecordingOscQueue
    from tests.helpers.translation_owners import compose_translation_test_harness

    harness = compose_translation_test_harness(
        stt=None,
        llm=None,
        osc=RecordingOscQueue(),
        low_latency_mode=low_latency,
        low_latency_finalize_wait_ms=400,
    )
    app = SimpleNamespace(
        conversation_history=ConversationHistory(), view_dashboard=SimpleNamespace(is_stt_on=True)
    )
    app.dictation_source = _AgentDictationSource(app)
    presentation = FletUiPresentationAdapter(app)
    harness.self_owner.mic_final_sink = presentation.mic_final_sink
    bridge = presentation.create_ui_event_bridge(
        event_queue=harness.ui_events, runtime_logging=None
    )
    owner = Owner(snapshot())
    view, tasks = view_for(owner, dictation=app.dictation_source)
    try:
        await harness.start()
        view._voice_tile._on_click()
        await receive_gemini_receipt_before_and_after_recording_start(harness.self_owner)
        assert not harness.ui_events.empty()
        assert view._input.value == "current"
        if low_latency:
            assert harness.self_owner.merge_buffer is not None
        view._voice_tile._on_click()
        await harness.translation_turns.wait_for_idle()
        while not harness.ui_events.empty():
            await bridge._handle_event(harness.ui_events.get_nowait())
        await asyncio.gather(*tasks, return_exceptions=True)
        assert [call for call in owner.calls if call[0] == "send"] == [("send", "current")]
    finally:
        view._stop_dictation(send=False)
        await asyncio.gather(*tasks, return_exceptions=True)
        await harness.stop()


@pytest.mark.asyncio
async def test_started_application_delivers_fresh_self_finals_to_voice_draft(tmp_path, monkeypatch):
    from puripuly_heart.composition.application_runtime import compose_application_runtime
    from puripuly_heart.ui.app import _AgentDictationSource
    from tests.app.test_application_control_contract import isolated_settings

    monkeypatch.setenv("PURIPULY_HEART_SECRETS_PASSPHRASE", "isolated-test-passphrase")
    path = tmp_path / "settings.json"
    isolated_settings(path)
    host = SimpleNamespace(
        conversation_history=ConversationHistory(),
        view_dashboard=SimpleNamespace(is_stt_on=True, set_self_turn=lambda _snapshot: None),
    )
    host.dictation_source = _AgentDictationSource(host)
    application = compose_application_runtime(
        presentation=FletUiPresentationAdapter(host), config_path=path
    )
    owner = Owner(snapshot())
    view, tasks = view_for(owner, dictation=host.dictation_source)
    try:
        await application.start()
        view._input.value = "draft"
        view._voice_tile._on_click()
        await receive_gemini_receipt_before_and_after_recording_start(
            application.control().pipeline.self_translation_channel
        )
        assert view._input.value == "draft current"
        assert not any(
            record.turn_status == "complete"
            for record in host.conversation_history.conversation_records
        )
        view._stop_dictation(send=False)
        assert view._input.value == "draft current"
        async with asyncio.timeout(5):
            while not any(
                record.channel == "self" and record.turn_status == "complete"
                for record in host.conversation_history.conversation_records
            ):
                await asyncio.sleep(0.01)
        assert [
            record.source_text
            for record in host.conversation_history.conversation_records
            if record.channel == "self"
        ] == ["old,current"]
        assert view._input.value == "draft current"
        assert not [call for call in owner.calls if call[0] == "send"]
    finally:
        view._stop_dictation(send=False)
        await asyncio.gather(*tasks, return_exceptions=True)
        await application.stop()


@pytest.mark.asyncio
async def test_voice_limit_ends_dictation_and_keeps_text(monkeypatch):
    monkeypatch.setattr(agent_chat, "DICTATION_LIMIT_S", 0.01)
    owner = Owner(snapshot())
    dictation = Dictation()
    view, tasks = view_for(owner, dictation=dictation)
    view._voice_tile._on_click()
    dictation.callback("u1", "아직 보내지 마", True)
    await asyncio.gather(*tasks, return_exceptions=True)
    assert view._input.value == "아직 보내지 마"
    assert not any(call[0] == "send" for call in owner.calls)
    assert view._voice_tile._label == "VOICE" and dictation.restored == 1


def test_voice_tile_does_not_change_while_puri_works():
    owner = Owner(snapshot(busy=True, phase="working", active_tool=("read_app", "overview")))
    view = AgentChatView(owner)
    assert view._voice_tile._label == "VOICE"
    live = [item for item in view._messages.controls if item.key == "status:live"]
    assert texts(live[0]) == ["앱 상태 확인 중"]


def test_turn_result_line_comes_from_actual_tool_results():
    owner = Owner(snapshot(busy=True, phase="working"))
    view = AgentChatView(owner)
    view.did_mount()
    results = (AgentToolResult("a", "audio", "observed", {}),)
    owner.publish(
        snapshot(
            messages=(AgentMessage("user", "q"), AgentMessage("assistant", "답이에요.")),
            tool_results=results,
        )
    )
    status = [item for item in view._messages.controls if item.key == "status:1"]
    assert texts(status[0]) == ["마이크 상태 확인함"]


@pytest.mark.asyncio
async def test_error_entry_sends_the_error_with_its_diagnostic_id():
    owner = Owner(snapshot())
    view, tasks = view_for(owner)
    view._open_history()
    view.ask_about_error("Deepgram 인증에 실패했어요", "diag-1")
    await asyncio.gather(*tasks)
    assert owner.calls == [("send", "이 오류를 봐줘. Deepgram 인증에 실패했어요", "diag-1")]
    assert left(view) is view._home


def test_without_a_connection_the_screen_stays_but_input_is_closed():
    view = AgentChatView(Owner(snapshot(enabled=False)))
    line = [item for item in view._messages.controls if item.key == "system:unavailable"]
    assert texts(line[0]) == ["Puri에 연결할 수 없어요"]
    assert view._input.disabled and view._voice_tile.disabled and view._new_tile.disabled
    assert not view._history_tile.disabled and not view._folder_tile.disabled


def test_history_card_shows_manual_original_and_translation_as_one_bubble():
    from puripuly_heart.core.conversation_history import ConversationHistory

    logs = ConversationHistory()
    for source, translation, target in (("안녕", None, None), (None, "你好", 0)):
        logs.append_conversation_record(
            source="You",
            channel="self",
            utterance_id="m1",
            source_text=source,
            translated_text=translation,
            source_language="ko",
            target_language="zh-CN" if translation else None,
            target_index=target,
            parent_utterance_id="m1",
        )
    view = AgentChatView(Owner(snapshot()), AgentChatHooks(conversation_history=logs))
    view._open_history()
    (row,) = view._history_content.controls
    assert [text for text in texts(row) if text != row_time(row)] == ["안녕", "你好"]
    source, translation = agent_chat._texts(row)[:2]
    assert source.font_family == font_for_language("ko")
    assert translation.font_family == font_for_language("zh-CN")
    assert source.font_family != translation.font_family


def row_time(row):
    return agent_chat._texts(row)[-1].value


def scroll_event(view, pixels, extent, delta, *, viewport=600, user=True):
    Context().run(_scroll_event, view, pixels, extent, delta, viewport, user)


def _scroll_event(view, pixels, extent, delta, viewport, user):
    ft.context.reset_auto_update()
    on_scroll = view._history_list.on_scroll
    metrics = dict(pixels=pixels, max_scroll_extent=extent, viewport_dimension=viewport)
    if user and delta is not None:
        direction = ft.ScrollDirection.REVERSE if delta > 0 else ft.ScrollDirection.FORWARD
        on_scroll(
            SimpleNamespace(
                event_type=ft.ScrollType.USER, direction=direction, scroll_delta=None, **metrics
            )
        )
    on_scroll(SimpleNamespace(event_type=ft.ScrollType.UPDATE, scroll_delta=delta, **metrics))
    if user and delta is not None:
        on_scroll(SimpleNamespace(event_type=ft.ScrollType.END, scroll_delta=None, **metrics))


def add_history_record(history, identity, *, source=None, translation=None, revision=1):
    history.append_conversation_record(
        source="Listen",
        channel="peer",
        utterance_id=identity,
        source_text=source,
        translated_text=translation,
        source_language="en",
        target_language="ko",
        peer_caption_revision=revision,
    )


def test_history_entrances_only_when_following_live_and_preserve_source(timed_chat, monkeypatch):
    make, advance = timed_chat
    history = ConversationHistory()
    add_history_record(history, "first", source="First")
    view, page, _ = make(Owner(snapshot()), conversation_history=history)
    view._open_history()
    (first,) = view._history_content.controls
    source = agent_chat._texts(first)[0]
    assert first.opacity == 1

    add_history_record(history, "first", source="First", translation="처음", revision=2)
    add_history_record(history, "second", source="Second")
    add_history_record(history, "third", source="Third")
    view._refresh_history()
    retained, second, third = view._history_content.controls
    assert retained is first
    assert agent_chat._texts(retained)[0] is source
    (translation,) = view._history_rows[first.key].translations.values()
    assert first.opacity == 1
    assert translation.opacity == second.opacity == third.opacity == 0
    for control in (translation, second, third):
        Mount(monkeypatch, control, page)
    advance(31)
    assert translation.opacity == 1
    assert translation.animate_opacity == ft.Animation(240, ft.AnimationCurve.EASE_OUT_CUBIC)
    assert second.opacity == third.opacity == 0
    advance(125)
    assert second.opacity == 1 and third.opacity == 0

    scroll_event(view, 450, 850, -400)
    assert third.opacity == 1
    assert third.animate_opacity == motion.INSTANT
    advance(200)
    assert third.animate_opacity == motion.INSTANT
    add_history_record(history, "fourth", source="Fourth")
    view._refresh_history()
    assert view._history_content.controls[-1].opacity == 1
    assert texts(view._history_content.controls[-1])[0] == "Fourth"
    view._close_history()
    add_history_record(history, "fifth", source="Fifth")
    view._open_history()
    assert view._history_content.controls[-1].opacity == 1
    assert texts(view._history_content.controls[-1])[0] == "Fifth"


def test_history_animates_new_target_not_existing_revision_in_same_batch(timed_chat):
    make, _ = timed_chat
    history = ConversationHistory()
    utterance = uuid4()
    source = "こんにちは"
    primary = SelfTurnTargetPresentation(
        "en", 1, "ready", Translation(utterance, "Hi", source_text=source, target_language="en")
    )
    secondary = SelfTurnTargetPresentation("ko", 1, "pending")
    turn = SelfTurnPresentation(
        utterance_id=utterance,
        turn_generation=1,
        turn_order=1,
        revision=1,
        source_revision=1,
        source_text=source,
        source_language="ja",
        source_closed=True,
        status="active",
        targets=(primary, secondary),
        created_at=0.0,
    )
    history.update_self_turn(turn, source="Mic")
    view, _, _ = make(Owner(snapshot()), conversation_history=history)
    view._open_history()
    (row,) = view._history_content.controls
    (old_primary,) = view._history_rows[row.key].translations.values()

    revised = replace(
        primary,
        translation=Translation(utterance, "Hello", source_text=source, target_language="en"),
    )
    attached = replace(
        secondary,
        status="ready",
        translation=Translation(utterance, "안녕하세요", source_text=source, target_language="ko"),
    )
    history.update_self_turn(replace(turn, revision=2, targets=(revised, attached)), source="Mic")
    view._refresh_history()
    current_primary, new_secondary = view._history_rows[row.key].translations.values()
    assert view._history_content.controls[0] is row
    assert current_primary is old_primary
    assert texts(current_primary) == ["Hello"] and current_primary.opacity == 1
    assert texts(new_secondary) == ["안녕하세요"] and new_secondary.opacity == 0


@pytest.mark.parametrize("first_language", ["en", "ko"], ids=["primary-first", "secondary-first"])
def test_history_keeps_visible_representative_across_duplicate_and_split(
    timed_chat, first_language
):
    make, _ = timed_chat
    history = ConversationHistory()
    utterance = uuid4()
    primary = SelfTurnTargetPresentation("en", 1, "ready", Translation(utterance, "42"))
    secondary = SelfTurnTargetPresentation("ko", 1, "ready", Translation(utterance, "42"))
    initial = tuple(
        (
            target
            if target.target_language == first_language
            else replace(target, status="pending", translation=None)
        )
        for target in (primary, secondary)
    )
    turn = SelfTurnPresentation(
        utterance_id=utterance,
        turn_generation=1,
        turn_order=1,
        revision=1,
        source_revision=1,
        source_text="42",
        source_language="ja",
        source_closed=True,
        status="active",
        targets=initial,
        created_at=0.0,
    )
    history.update_self_turn(turn, source="Mic")
    view, _, _ = make(Owner(snapshot()), conversation_history=history)
    view._open_history()
    (row,) = view._history_content.controls
    (existing,) = view._history_rows[row.key].translations.values()

    history.update_self_turn(replace(turn, revision=2, targets=(primary, secondary)), source="Mic")
    view._refresh_history()
    (retained,) = view._history_rows[row.key].translations.values()
    assert retained is existing and retained.opacity == 1
    assert retained.content.font_family == font_for_language(first_language)

    distinct = replace(primary, translation=Translation(utterance, "Forty-two"))
    history.update_self_turn(replace(turn, revision=3, targets=(distinct, secondary)), source="Mic")
    view._refresh_history()
    attached, still_retained = view._history_rows[row.key].translations.values()
    assert texts(attached) == ["Forty-two"] and attached.opacity == 0
    assert texts(still_retained) == ["42"]
    assert still_retained is existing and still_retained.opacity == 1
    assert still_retained.content.font_family == font_for_language("ko")


def test_history_late_two_target_readings_keep_rows_scroll_and_plain_text(timed_chat, monkeypatch):
    make, advance = timed_chat
    history = ConversationHistory()
    service = ReadingService()
    held = {}
    jumps = []

    async def scroll_to(_listing, *, offset, duration, curve):
        jumps.append(offset)

    monkeypatch.setattr(agent_chat.PuriScrollView, "scroll_to", scroll_to)

    def subscribe(text, context, ready):
        held[context.target_language] = ready
        return SimpleNamespace(cancel=lambda: held.pop(context.target_language, None))

    monkeypatch.setattr(service, "subscribe", subscribe)
    history.bind_readings(service)
    utterance = uuid4()
    turn = SelfTurnPresentation(
        utterance,
        1,
        1,
        1,
        1,
        "Tokyo",
        "en",
        True,
        "complete",
        tuple(
            SelfTurnTargetPresentation(lang, 1, "ready", Translation(utterance, "東京"))
            for lang in ("ja", "zh-CN")
        ),
        0.0,
    )
    history.update_self_turn(turn, source="Manual")
    view, _, _ = make(Owner(snapshot()), conversation_history=history, run_tasks=True)
    view._open_history()
    (row,) = view._history_content.controls
    entry = view._history_rows[row.key]
    (ordinary,) = entry.translations.values()
    ordinary_size = ordinary.content.size
    source_size = entry.source.content.size
    assert not ordinary.content.reserve_readings and not ordinary.content.reading_runs
    view._history_list.on_size_change(SimpleNamespace(height=200))
    view._history_content.on_size_change(SimpleNamespace(height=700))
    advance(51)
    advance(0)
    scroll_event(view, 123, 500, -377, viewport=200)
    service.configure(enabled=frozenset({"ja", "zh"}))
    history.refresh_readings()
    advance(0)
    jp, cn = entry.translations.values()
    assert all(
        label.content.reserve_readings
        and not label.content.reading_runs
        and label.content.size == ordinary_size
        for label in (jp, cn)
    )

    refresh_ms = round(agent_chat.HISTORY_REFRESH_S * 1000) + 1
    held.pop("zh-CN")(
        ReadingAnnotation("東京", (ReadingSpan(0, 2, "東京", "dōng jīng", "zh", "pinyin"),))
    )
    advance(refresh_ms)
    advance(0)
    assert cn.content.reading_runs == [("東京", "dōng jīng")] and not jp.content.reading_runs
    held.pop("ja")(
        ReadingAnnotation("東京", (ReadingSpan(0, 2, "東京", "とうきょう", "ja", "furigana"),))
    )
    advance(refresh_ms)
    advance(0)
    assert jp.content.reading_runs == [("東京", "とうきょう")]
    assert view._history_content.controls == [row]
    assert tuple(entry.translations.values()) == (jp, cn)
    assert jp.opacity == cn.opacity == 1 and jp.content.value == cn.content.value == "東京"
    assert jp.content.size == cn.content.size == ordinary_size
    assert entry.source.content.size == source_size
    assert not view._history_scroll.at_end and view._history_scroll.offset == 123
    assert jumps == [-1]
    assert [record.translated_text for record in history.conversation_records] == ["東京", "東京"]
    service.close()


@pytest.mark.parametrize("reading_older", [False, True], ids=["at-latest", "reading-older"])
def test_history_keeps_reopen_restore_when_translation_arrives_before_native_jump(
    timed_chat, monkeypatch, reading_older
):
    make, advance = timed_chat
    history = ConversationHistory()
    add_history_record(history, "first", source="First")
    calls = []

    async def scroll_to(_listing, *, offset, duration, curve):
        calls.append((offset, duration))

    monkeypatch.setattr(agent_chat.PuriScrollView, "scroll_to", scroll_to)
    view, _, _ = make(Owner(snapshot()), conversation_history=history, run_tasks=True)
    view._open_history()
    view._history_list.on_size_change(SimpleNamespace(height=200))
    view._history_content.on_size_change(SimpleNamespace(height=700))
    advance(51)
    advance(0)
    assert calls == [(-1, 0)]
    if reading_older:
        scroll_event(view, 230, 500, -270, viewport=200)
    view._close_history()
    view._open_history()
    advance(0)

    add_history_record(history, "first", source="First", translation="처음", revision=2)
    advance(0)
    assert "처음" in texts(view._history_content.controls[0])
    assert calls == [(-1, 0)]
    advance(51)
    advance(0)
    assert calls == [(-1, 0), (230 if reading_older else -1, 0)]


@pytest.mark.asyncio
async def test_history_follow_does_not_unpin_or_page_until_real_input(monkeypatch):
    monkeypatch.setattr(agent_chat, "HISTORY_PAGE_ROWS", 3)
    history = ConversationHistory()
    for i in range(7):
        add_history_record(history, str(i), source=f"Turn {i}")
    calls = []

    async def scroll_to(_listing, *, offset, duration, curve):
        calls.append((offset, duration, curve))

    monkeypatch.setattr(agent_chat.PuriScrollView, "scroll_to", scroll_to)
    view, tasks = view_for(Owner(snapshot()), conversation_history=history)
    view._open_history()
    await asyncio.gather(*tasks)
    assert calls[-1][0:2] == (0, 0)
    add_history_record(history, "7", source="Turn 7")
    await asyncio.gather(*tasks)
    await asyncio.gather(*tasks)
    assert calls[-1] == (0, 220, ft.AnimationCurve.EASE_OUT_CUBIC)

    listing = view._history_list
    automatic_updates = []

    class EventSession:
        components_mode = False
        index = {listing._i: listing}
        page = SimpleNamespace(_services=SimpleNamespace(unregister_services=lambda: None))
        after_event = Session.after_event

        async def _Session__auto_update(self, control):
            automatic_updates.append(control)

    mounted_list = Mount(monkeypatch, listing, SimpleNamespace(session=EventSession()))
    for kind, pixels, delta in (("start", 210, None), ("update", 180, -30)):
        await asyncio.create_task(
            listing._trigger_event(
                "scroll",
                {
                    "event_type": kind,
                    "pixels": pixels,
                    "min_scroll_extent": 0,
                    "max_scroll_extent": 240,
                    "viewport_dimension": 80,
                    "scroll_delta": delta,
                },
            )
        )
    assert not automatic_updates
    assert not mounted_list.updates
    assert view._history_scroll.at_end
    assert view._history_scroll.offset == 0
    assert len(view._history_content.controls) == 3

    scroll_event(view, 210, 240, 30, viewport=80)
    assert not view._history_scroll.at_end
    assert view._history_scroll.offset == 210
    assert len(view._history_content.controls) == 6
    assert mounted_list.updates == 1
    view.will_unmount()


@pytest.mark.parametrize(
    "scenario", ["after_follow", "away", "toward", "toward_unended", "retarget", "resized"]
)
@pytest.mark.asyncio
async def test_history_recognizes_native_track_scroll_without_user_notification(scenario):
    tasks = []

    class Listing:
        reverse = False

        async def scroll_to(self, *, offset, duration, curve):
            assert (offset, duration) == (-1, 220)

    def run(factory):
        tasks.append(asyncio.create_task(factory()))

    memory = agent_chat._ScrollMemory(Listing(), run)

    def native(kind, pixels, delta=None, *, viewport=80, extent=500):
        return memory.observe(
            SimpleNamespace(
                event_type=kind,
                pixels=pixels,
                max_scroll_extent=extent,
                viewport_dimension=viewport,
                scroll_delta=delta,
            )
        )

    memory.follow()
    await asyncio.gather(*tasks)
    native(ft.ScrollType.START, 400)
    assert not native(ft.ScrollType.UPDATE, 450, 50)
    assert memory.at_end and memory.offset == 0
    if scenario in {"toward_unended", "retarget"}:
        assert not native(ft.ScrollType.UPDATE, 470, 20)
        memory.follow()
        assert len(tasks) == 1
        if scenario == "toward_unended":
            assert native(ft.ScrollType.UPDATE, 520, 50, extent=660)
            assert not memory.at_end
            assert memory.restore_offset == 520
            memory.follow()
            assert len(tasks) == 1
        else:
            assert not native(ft.ScrollType.UPDATE, 500, 30, extent=660)
            assert not native(ft.ScrollType.END, 500, extent=660)
            assert memory.at_end
            assert len(tasks) == 2
            await asyncio.gather(*tasks)
        return
    if scenario == "resized":
        assert not native(ft.ScrollType.UPDATE, 470, 20, viewport=60)
        assert not native(ft.ScrollType.END, 470, viewport=60)
        assert memory.at_end and memory.offset == 0
        return
    if scenario == "toward":
        assert not native(ft.ScrollType.UPDATE, 490, 40)
        assert native(ft.ScrollType.END, 490)
        reader_offset = 490
    else:
        origin = 450
        if scenario == "after_follow":
            assert not native(ft.ScrollType.UPDATE, 500, 50)
            native(ft.ScrollType.END, 500)
            native(ft.ScrollType.START, 500)
            origin = 500
        reader_offset = 350
        assert native(ft.ScrollType.UPDATE, reader_offset, reader_offset - origin)
        native(ft.ScrollType.END, reader_offset)
    assert not memory.at_end
    assert memory.restore_offset == reader_offset
    memory.follow()
    assert len(tasks) == 1
    native(ft.ScrollType.START, reader_offset)
    assert native(ft.ScrollType.UPDATE, 500, 500 - reader_offset)
    assert memory.at_end


@pytest.mark.asyncio
async def test_lists_return_to_the_end_or_to_the_last_read_position():
    calls = []
    tasks = []

    class Listing:
        reverse = False

        async def scroll_to(self, *, offset, duration, curve):
            calls.append((offset, duration))

    def run(factory):
        assert inspect.iscoroutinefunction(factory)
        task = asyncio.get_running_loop().create_task(factory())
        tasks.append(task)
        return task

    memory = agent_chat._ScrollMemory(Listing(), run)
    memory.follow()
    memory.restore()
    await asyncio.gather(*tasks)
    assert calls == [(-1, 0)]
    memory.remember(SimpleNamespace(pixels=120.0, max_scroll_extent=600.0))
    memory.follow()
    memory.restore()
    await asyncio.gather(*tasks)
    assert calls == [(-1, 0), (120.0, 0)]
    memory.remember(SimpleNamespace(pixels=590.0, max_scroll_extent=600.0))
    memory.follow()
    await asyncio.gather(*tasks)
    assert calls[-1] == (-1, 220)


@pytest.mark.asyncio
async def test_history_user_input_supersedes_an_inflight_restore():
    calls = []
    tasks = []

    class Listing:
        reverse = False

        async def scroll_to(self, *, offset, duration, curve):
            calls.append((offset, duration))

    def run(factory):
        tasks.append(asyncio.create_task(factory()))

    memory = agent_chat._ScrollMemory(Listing(), run)
    memory.restore(offset=150)
    await asyncio.sleep(0)
    memory.observe(
        SimpleNamespace(event_type=ft.ScrollType.USER, direction=ft.ScrollDirection.FORWARD)
    )
    memory.observe(
        SimpleNamespace(
            event_type=ft.ScrollType.UPDATE, pixels=200, max_scroll_extent=500, scroll_delta=-20
        )
    )
    await asyncio.gather(*tasks)
    assert calls == []
    assert memory.restore_offset == 200


def test_history_back_label_follows_current_locale_and_drops_stale_hover():
    set_locale("en")
    view = AgentChatView(Owner(snapshot()))
    set_locale("ko")
    view._open_history()
    back_text = back(left(view)).content
    assert back_text.value == "돌아가기"
    back(left(view)).on_hover(SimpleNamespace(data=True))
    assert back_text.color == agent_chat.COLOR_PRIMARY
    back(left(view)).on_click(None)
    view._open_history()
    assert back(left(view)).content.color == agent_chat.COLOR_SECONDARY


@pytest.mark.asyncio
async def test_open_history_batches_changes_and_catches_up_after_unmount(monkeypatch):
    monkeypatch.setattr(agent_chat, "HISTORY_REFRESH_S", 0)
    history = ConversationHistory()

    def add(identity, text, *, revision=1):
        history.append_conversation_record(
            source="Listen",
            channel="peer",
            utterance_id=identity,
            source_text=text,
            translated_text=None,
            peer_caption_revision=revision,
        )

    add("a", "first")
    view, tasks = view_for(Owner(snapshot()), conversation_history=history)
    view._open_history()
    await asyncio.gather(*tasks)
    (first,) = view._history_content.controls
    tasks.clear()

    add("a", "duplicate")
    assert tasks == []
    add("b", "next")
    add("b", "revised", revision=2)
    assert len(tasks) == 1
    await asyncio.gather(*tasks)
    assert view._history_content.controls[0] is first
    assert texts(view._history_content.controls[1])[0] == "revised"

    add("b", "newer", revision=3)
    view.will_unmount()
    await asyncio.gather(*tasks)
    assert texts(view._history_content.controls[1])[0] == "revised"
    tasks.clear()
    add("c", "arrived offscreen")
    assert tasks == []
    remount_rows = []

    def record_update(control):
        if control is view:
            remount_rows.extend(texts(row)[0] for row in view._history_content.controls)

    monkeypatch.setattr(agent_chat, "update_control_if_mounted", record_update)
    view.did_mount()
    assert remount_rows == [
        "first",
        "newer",
        "arrived offscreen",
    ]
    await asyncio.gather(*tasks)

    view._close_history()
    tasks.clear()
    add("d", "arrived while closed")
    assert tasks == []
    view._open_history()
    assert texts(view._history_content.controls[-1])[0] == "arrived while closed"
    await asyncio.gather(*tasks)
    view.will_unmount()


@pytest.mark.asyncio
async def test_open_history_shows_managed_self_turn_and_its_translation(monkeypatch):
    monkeypatch.setattr(agent_chat, "HISTORY_REFRESH_S", 0)
    history = ConversationHistory()
    view, tasks = view_for(Owner(snapshot()), conversation_history=history)
    adapter = FletUiPresentationAdapter(SimpleNamespace(conversation_history=history))
    bridge = adapter.create_ui_event_bridge(event_queue=asyncio.Queue(), runtime_logging=None)
    utterance_id = uuid4()
    source_text = "最初の文です。"
    translated_text = "This is the first sentence."
    source = SelfTurnPresentation(
        utterance_id=utterance_id,
        turn_generation=1,
        turn_order=1,
        revision=1,
        source_revision=1,
        source_text=source_text,
        source_language="ja",
        source_closed=True,
        status="active",
        targets=(SelfTurnTargetPresentation("en", 1, "pending"),),
        created_at=0.0,
    )
    final = replace(
        source,
        revision=2,
        status="complete",
        targets=(
            replace(
                source.targets[0],
                status="ready",
                translation=Translation(
                    utterance_id,
                    translated_text,
                    source_text=source_text,
                    source_language="ja",
                    target_language="en",
                ),
            ),
        ),
    )

    async def settle():
        for task in tasks:
            await task
        tasks.clear()

    async def publish(turn):
        await bridge._handle_event(
            UIEvent(
                UIEventType.SELF_TURN_UPDATED,
                utterance_id=utterance_id,
                payload=turn,
                source="Mic",
                runtime_log_handled=True,
            )
        )
        await settle()

    def visible_rows():
        return [(row.key, texts(row)[:-1]) for row in view._history_content.controls]

    key = f"self:{utterance_id}"
    try:
        view._open_history()
        await settle()
        assert visible_rows() == []

        await publish(source)
        assert visible_rows() == [(key, [source_text])]

        await publish(final)
        assert visible_rows() == [(key, [source_text, translated_text])]

        await publish(source)
        assert visible_rows() == [(key, [source_text, translated_text])]
    finally:
        view.will_unmount()
        bridge.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("return_by", ["scroll", "layout"])
async def test_small_history_stays_paged_when_live_turns_arrive_while_reading(
    monkeypatch, return_by
):
    monkeypatch.setattr(agent_chat, "HISTORY_REFRESH_S", 0)
    history = ConversationHistory()
    offsets = []
    axis_applied = asyncio.Event()

    async def scroll_to(listing, *, offset, duration, curve):
        offsets.append(offset)
        if listing.reverse and offset == 0:
            await axis_applied.wait()

    monkeypatch.setattr(agent_chat.PuriScrollView, "scroll_to", scroll_to)

    def add(i, *, correction=None, revision=1):
        history.append_conversation_record(
            source="Listen",
            channel="peer",
            utterance_id=str(i),
            source_text=f"turn {i}",
            translated_text=correction,
            peer_caption_revision=revision,
        )

    def numbers():
        return [texts(row)[0] for row in view._history_content.controls]

    def scroll(pixels, extent, delta):
        scroll_event(view, pixels, extent, delta)

    for i in range(20):
        add(i)
    if return_by == "layout":
        add(15, correction="Long correction\n" * 20, revision=2)
    view, tasks = view_for(Owner(snapshot()), conversation_history=history)
    view._open_history()
    view._history_list.on_size_change(SimpleNamespace(height=600))
    await asyncio.gather(*tasks)
    scroll(350, 700, -350)
    reader = view._history_content.controls[6]
    offsets.clear()

    for start, stop in ((20, 25), (25, 250), (250, 1250)):
        tasks.clear()
        for i in range(start, stop):
            add(i)
        await asyncio.gather(*tasks)
        assert numbers() == [f"turn {i}" for i in range(24)]
        assert view._history_content.controls[6] is reader
        assert offsets == []

    tasks.clear()
    view._close_history()
    view._open_history()
    await asyncio.gather(*tasks)
    assert view._history_content.controls[6] is reader
    assert offsets == [350]

    tasks.clear()
    add(1248, correction="corrected under the same turn", revision=2)
    await asyncio.gather(*tasks)
    tasks.clear()
    if return_by == "scroll":
        scroll(930, 950, None)
        assert numbers() == [f"turn {i}" for i in range(24)]
        scroll(930, 950, 580)
        scroll(950, 950, 20)
        await asyncio.sleep(0)
        scroll(950, 950, 10)
        scroll(950, 950, None)
    else:
        view._history_content.on_size_change(SimpleNamespace(height=2100))
        scroll(1200, 1500, 850)
        add(15, correction="Short correction", revision=3)
        await asyncio.gather(*tasks)
        assert numbers() == [f"turn {i}" for i in range(24)]
        view._history_content.on_size_change(SimpleNamespace(height=1550))
    axis_applied.set()
    await asyncio.gather(*tasks)
    assert numbers() == [f"turn {i}" for i in range(1226, 1250)]
    assert "corrected under the same turn" in texts(view._history_content.controls[-2])
    assert view._history_scroll.at_end
    assert offsets[-1] == 0
    scroll(900, 950, 900)
    assert numbers() == [f"turn {i}" for i in range(1202, 1250)]
    view.will_unmount()


@pytest.mark.asyncio
async def test_history_keeps_older_position_after_paging_and_newer_growth(monkeypatch):
    monkeypatch.setattr(agent_chat, "HISTORY_PAGE_ROWS", 3)
    monkeypatch.setattr(agent_chat, "HISTORY_REFRESH_S", 0)
    history = ConversationHistory()
    viewport = 80
    extent = 0
    offsets = []

    async def scroll_to(_listing, *, offset, duration, curve):
        pixels = extent + offset + 1 if offset < 0 else offset
        offsets.append(pixels)

    monkeypatch.setattr(agent_chat.PuriScrollView, "scroll_to", scroll_to)

    def add(i, translation=None):
        history.append_conversation_record(
            source="Listen",
            channel="peer",
            utterance_id=str(i),
            source_text=f"turn {i}" if translation is None else None,
            translated_text=translation,
            peer_caption_revision=1,
        )

    for i in range(9):
        add(i)
    view, tasks = view_for(Owner(snapshot()), conversation_history=history)

    def visible_rows():
        return [texts(row)[0] for row in view._history_content.controls]

    def layout(height):
        nonlocal extent
        extent = height - viewport
        view._history_content.on_size_change(SimpleNamespace(height=height))

    def scroll(pixels, delta):
        scroll_event(view, pixels, extent, delta, viewport=viewport)

    view._open_history()
    view._history_list.on_size_change(SimpleNamespace(height=viewport))
    layout(300)
    await asyncio.gather(*tasks)
    assert view._history_list.reverse
    assert offsets == [0]
    assert visible_rows() == [f"turn {i}" for i in (6, 7, 8)]

    scroll(160, 160)
    layout(600)
    scroll(450, 290)
    layout(900)
    assert visible_rows() == [f"turn {i}" for i in range(9)]
    older_position = extent - 450
    reader_row = view._history_content.controls[3]

    view._close_history()
    add(8, "A newer bubble received a translation while History was closed. " * 8)
    add(9)
    view._open_history()
    layout(1000)
    await asyncio.gather(*tasks)
    assert view._history_content.controls[3] is reader_row
    assert visible_rows()[-1] == "turn 8"
    assert len(texts(view._history_content.controls[-1])) == 3
    assert extent - offsets[-1] == older_position

    scroll(offsets[-1], offsets[-1])
    tasks.clear()
    add(7, "Another newer bubble received a translation while History stayed open. " * 8)
    await asyncio.gather(*tasks)
    layout(1100)
    await asyncio.gather(*tasks)
    assert view._history_content.controls[3] is reader_row
    assert len(texts(view._history_content.controls[-2])) == 3
    assert extent - offsets[-1] == older_position

    assert view._history_list.scroll_interval == -1
    scroll(60, 60 - offsets[-1])
    assert visible_rows()[-1] == "turn 8"
    scroll(0, -60)
    await asyncio.gather(*tasks)
    assert visible_rows()[-1] == "turn 9"
    assert offsets[-1] == 0

    view._close_history()
    view._open_history()
    assert visible_rows() == [f"turn {i}" for i in (7, 8, 9)]
    await asyncio.gather(*tasks)
    view.will_unmount()


@pytest.mark.asyncio
async def test_history_keeps_surviving_reader_position_when_older_rows_are_pruned(monkeypatch):
    from puripuly_heart.core.conversation_history import ConversationHistory

    monkeypatch.setattr(agent_chat, "HISTORY_PAGE_ROWS", 3)
    history = ConversationHistory(max_entries=4, cleanup_batch=2)
    offsets = []

    async def scroll_to(_listing, *, offset, duration, curve):
        offsets.append(offset)

    monkeypatch.setattr(agent_chat.PuriScrollView, "scroll_to", scroll_to)

    def add(i):
        history.append_conversation_record(
            source="Listen",
            channel="peer",
            utterance_id=str(i),
            source_text=f"turn {i}",
            translated_text=None,
        )

    def scroll(pixels, extent, delta):
        scroll_event(view, pixels, extent, delta, viewport=80)

    for i in range(5):
        add(i)
    view, tasks = view_for(Owner(snapshot()), conversation_history=history)
    view._open_history()
    await asyncio.gather(*tasks)
    scroll(160, 220, 160)
    scroll(200, 420, 40)
    reader_row = view._history_content.controls[2]
    assert texts(reader_row)[0] == "turn 2"

    view._close_history()
    add(5)
    add(6)
    view._open_history()
    await asyncio.gather(*tasks)
    assert view._history_content.controls[0] is reader_row
    assert [texts(row)[0] for row in view._history_content.controls] == [
        "turn 2",
        "turn 3",
        "turn 4",
    ]
    assert offsets[-1] == 200
    view.will_unmount()


@pytest.mark.asyncio
async def test_pruned_history_backfills_a_scrollable_window_and_can_reach_latest(monkeypatch):
    from puripuly_heart.core.conversation_history import ConversationHistory

    monkeypatch.setattr(agent_chat, "HISTORY_REFRESH_S", 0)
    history = ConversationHistory()

    def add(i):
        history.append_conversation_record(
            source="Listen",
            channel="peer",
            utterance_id=str(i),
            source_text=f"turn {i}",
            translated_text=None,
        )

    def attached():
        return [texts(row)[0] for row in view._history_content.controls]

    for i in range(1, 506):
        add(i)
    view, tasks = view_for(Owner(snapshot()), conversation_history=history)
    view._open_history()
    await asyncio.gather(*tasks)
    assert attached() == [f"turn {i}" for i in range(482, 506)]
    scroll_event(view, 150, 900, 150)

    tasks.clear()
    for i in range(506, 1502):
        add(i)
    await asyncio.gather(*tasks)
    assert len(history.conversation_records) == 1001
    assert attached() == [f"turn {i}" for i in range(501, 525)]

    scroll_event(view, 0, 900, -150)
    assert attached() == [f"turn {i}" for i in range(1478, 1502)]
    await asyncio.gather(*tasks)
    view.will_unmount()


def test_chat_input_focus_border_is_coral_before_and_after_dictation():
    dictation = Dictation()
    view = AgentChatView(Owner(snapshot()), AgentChatHooks(dictation=dictation))
    assert view._input.focused_border_color == agent_chat.COLOR_PRIMARY
    assert view._input.border_color == agent_chat.COLOR_DIVIDER
    view._voice_tile._on_click()
    view._stop_dictation(send=False)
    assert view._input.focused_border_color == agent_chat.COLOR_PRIMARY
    assert view._input.border_color == agent_chat.COLOR_DIVIDER


def test_app_dictation_observes_self_history_updates_and_unsubscribes(monkeypatch):
    from uuid import uuid4

    from puripuly_heart.core.conversation_history import ConversationHistory
    from puripuly_heart.domain.events import SelfTurnPresentation
    from puripuly_heart.ui import app as app_module

    monkeypatch.setattr(app_module.time, "monotonic", lambda: 10.0)
    history = ConversationHistory()
    source = app_module._AgentDictationSource(SimpleNamespace(conversation_history=history))
    received = []
    unsubscribe = source.observe(lambda *args: received.append(args))
    old = SelfTurnPresentation(
        utterance_id=uuid4(),
        turn_generation=1,
        turn_order=1,
        revision=1,
        source_revision=1,
        source_text="old speech",
        source_language="en",
        source_closed=False,
        status="active",
        targets=(),
        created_at=9.0,
    )
    history.update_self_turn(old, source="Mic")
    current = replace(old, utterance_id=uuid4(), source_text="draft", created_at=11.0)
    history.update_self_turn(current, source="Mic")
    history.update_self_turn(
        replace(current, utterance_id=uuid4(), source_text="manual"), source="You"
    )
    final = replace(
        current,
        revision=2,
        source_revision=2,
        source_text="final",
        source_closed=True,
        status="complete",
    )
    history.update_self_turn(final, source="Mic")
    unsubscribe()
    history.update_self_turn(
        replace(current, utterance_id=uuid4(), source_text="after unsubscribe"), source="Mic"
    )
    assert received == [
        (str(current.utterance_id), "draft", False),
        (str(current.utterance_id), "final", True),
    ]
