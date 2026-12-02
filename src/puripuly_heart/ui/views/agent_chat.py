from __future__ import annotations

import asyncio
import webbrowser
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache, partial
from math import inf
from typing import Protocol

import flet as ft

from puripuly_heart.app.ports.agent_chat import AgentChatPort, AgentChatSnapshot
from puripuly_heart.core.conversation_history import ConversationHistory
from puripuly_heart.ui import motion
from puripuly_heart.ui.agent_chat_model import (
    RESET_SEPARATORS,
    ChatItem,
    HistoryRow,
    LeftView,
    TranslationTarget,
    applied_label,
    assistant_lines,
    change_blocks,
    chat_items,
    done_status,
    history_rows,
    last_reply_index,
    response_handoff,
    select_left,
)
from puripuly_heart.ui.components.power_button import PowerButton
from puripuly_heart.ui.flet_runtime import (
    control_page,
    is_hover_active,
    run_control_method,
    update_control_if_mounted,
)
from puripuly_heart.ui.fonts import font_for_language
from puripuly_heart.ui.i18n import provider_label, t
from puripuly_heart.ui.motion import press
from puripuly_heart.ui.theme import (
    COLOR_DISPLAY_SOURCE,
    COLOR_DIVIDER,
    COLOR_ERROR,
    COLOR_NEUTRAL,
    COLOR_ON_BACKGROUND,
    COLOR_ON_PRIMARY_CONTAINER,
    COLOR_PRIMARY,
    COLOR_PRIMARY_CONTAINER,
    COLOR_SECONDARY,
    COLOR_SURFACE,
    COLOR_TRANS_ON,
    COLOR_TRANS_TONAL,
    COLOR_WINDOW_BACKGROUND,
)

LEFT_WIDTH = 491
BUBBLE_GAP = 72
SCROLL_END_SLACK = 24.0
SCROLL_RESTORE_DELAY_S = 0.05
SCROLL_CURVE = ft.AnimationCurve.EASE_OUT_CUBIC
CHAT_FOLLOW = ft.Animation(240, SCROLL_CURVE)
HISTORY_FOLLOW_MS = 220
ASSISTANT_CADENCE_S = 0.15
ASSISTANT_RISE = 7
ASSISTANT_ENTER = ft.Animation(260, SCROLL_CURVE)
USER_RISE = 5
USER_ENTER = ft.Animation(220, SCROLL_CURVE)
HISTORY_RISE = 6
HISTORY_TRANSLATION_RISE = 4
HISTORY_ENTER = ft.Animation(240, SCROLL_CURVE)
HISTORY_STAGGER_S = 0.125
HISTORY_BUBBLE_WIDTH = 380
BACK_HEIGHT = 52
PANEL_GAP = 24
BACK_OFFSET = BACK_HEIGHT + PANEL_GAP
FADE = ft.Animation(200, ft.AnimationCurve.EASE_OUT)
HOVER = ft.Animation(200, ft.AnimationCurve.EASE_OUT)
DICTATION_LIMIT_S = 60.0
HISTORY_REFRESH_S = 0.5
HISTORY_PAGE_ROWS = 24
HISTORY_MIN_ROW_HEIGHT = 48
X_CONTACT_URL = "https://x.com/kapitalismho"


class DictationSource(Protocol):
    def observe(self, callback: Callable[[str, str, bool], None]) -> Callable[[], None]: ...

    def ensure_capture(self) -> Callable[[], None]: ...


@dataclass(slots=True)
class AgentChatHooks:
    open_folder: Callable[[], None] | None = None
    show_snackbar: Callable[[str, str], None] | None = None
    conversation_history: ConversationHistory | None = None
    dictation: DictationSource | None = None
    run_task: Callable[[Callable[[], object]], object] | None = None


class _Dictation:
    def __init__(self) -> None:
        self.active = False
        self.order: list[str] = []
        self.texts: dict[str, str] = {}
        self.final: set[str] = set()
        self.base = ""
        self.unsubscribe: Callable[[], None] | None = None
        self.restore: Callable[[], None] | None = None
        self.timer: asyncio.Task | None = None

    def text(self) -> str:
        committed = [self.texts[key] for key in self.order if key in self.final and self.texts[key]]
        return " ".join(part for part in [self.base, *committed] if part)


@dataclass(slots=True)
class _ProgramScroll:
    offset: float
    animated: bool
    reverse: bool
    started: bool = False
    target: float | None = None
    extent: float = 0.0
    viewport: float = 0.0
    stable_target: bool = True

    def _target_at(self, extent: float) -> float:
        target = extent + self.offset + 1 if self.offset < 0 else self.offset
        return max(0.0, min(target, extent))

    def at_target(self, event: ft.OnScrollEvent) -> bool:
        return abs(event.pixels - self._target_at(event.max_scroll_extent)) <= 1.0

    def begin(self, event: ft.OnScrollEvent) -> None:
        self.started = True
        if self.animated:
            self.target = None
            self.stable_target = True
            self.track_geometry(event)

    def track_geometry(self, event: ft.OnScrollEvent) -> None:
        if self.target is None:
            self.extent = event.max_scroll_extent
            self.viewport = event.viewport_dimension
            self.target = self._target_at(self.extent)
        elif self.stable_target:
            self.stable_target = self._target_still_valid(event)

    def stopped_short(self, event: ft.OnScrollEvent) -> bool:
        return (
            self.target is not None
            and self.stable_target
            and self._target_still_valid(event)
            and abs(event.pixels - self.target) > 1.0
        )

    def passed_target(self, event: ft.OnScrollEvent) -> bool:
        if self.target is None or not self.stable_target:
            return False
        passed = self.target - event.pixels if self.reverse else event.pixels - self.target
        return passed > 1.0

    def reached_target(self, event: ft.OnScrollEvent) -> bool:
        return self.target is not None and abs(event.pixels - self.target) <= 1.0

    def _target_still_valid(self, event: ft.OnScrollEvent) -> bool:
        return self.viewport == event.viewport_dimension and self.extent <= event.max_scroll_extent


def _scroll_direction(delta: float) -> ft.ScrollDirection:
    return ft.ScrollDirection.REVERSE if delta > 0 else ft.ScrollDirection.FORWARD


class _ScrollMemory:
    """Keeps a list at its end while the reader is there, otherwise at the last read offset."""

    def __init__(self, listing: ft.ListView, run: Callable[[Callable[[], object]], object]) -> None:
        self.listing = listing
        self.offset = 0.0
        self.extent = 0.0
        self.at_end = True
        self._run = run
        self._revision = 0
        self._delay: asyncio.Future[None] | None = None
        self._instant_offset: float | None = None
        self._axis_sync_revision: int | None = None
        self._user_direction = ft.ScrollDirection.IDLE
        self._unmarked_reader = False
        self._program: _ProgramScroll | None = None
        self._deferred_follow = False

    def retire(self) -> None:
        self._user_direction = ft.ScrollDirection.IDLE
        self._unmarked_reader = False
        self._program = None
        self.supersede()

    def supersede(self) -> None:
        self._revision += 1
        self._instant_offset = None
        self._axis_sync_revision = None
        self._deferred_follow = False
        if self._delay is not None and not self._delay.done():
            self._delay.set_result(None)

    def observe(self, event: ft.OnScrollEvent) -> bool:
        if self._axis_sync_revision is not None:
            return False
        kind = event.event_type
        if kind == ft.ScrollType.USER:
            self._user_direction = event.direction or ft.ScrollDirection.IDLE
            if self._user_direction == ft.ScrollDirection.IDLE:
                return False
            self._take_reader_ownership()
            if self._moving_away(self._user_direction):
                self.at_end = False
            return True
        program = self._program
        if kind == ft.ScrollType.END:
            self._user_direction = ft.ScrollDirection.IDLE
            self._unmarked_reader = False
            if program is not None and program.started:
                if program.reverse == self.listing.reverse and program.stopped_short(event):
                    self._take_reader_ownership()
                    self.remember(event)
                    self.at_end = self._at_edge(event)
                    return True
                if program.reached_target(event) or program.at_target(event):
                    self._program = None
                    if self._deferred_follow:
                        self._deferred_follow = False
                        self.follow()
                else:
                    program.started = False
                    self._deferred_follow = False
            return False
        if kind == ft.ScrollType.START:
            if self._user_direction == ft.ScrollDirection.IDLE and not self._unmarked_reader:
                if program is not None and (program.animated or program.at_target(event)):
                    program.begin(event)
                else:
                    self._take_reader_ownership(unmarked=True)
            return False
        if kind != ft.ScrollType.UPDATE or not event.scroll_delta:
            return False
        if program is not None and program.animated and program.started:
            program.track_geometry(event)
        direction = self._user_direction
        if direction == ft.ScrollDirection.IDLE:
            direction = _scroll_direction(event.scroll_delta)
            if not self._unmarked_reader:
                if (
                    program is None
                    or not program.started
                    or program.reverse != self.listing.reverse
                    or (
                        not self._moving_away(direction) and not program.passed_target(event)
                        if program.animated
                        else program.at_target(event)
                    )
                ):
                    return False
                self._take_reader_ownership(unmarked=True)
        self.remember(event)
        if self._moving_away(direction) or (self._unmarked_reader and not self._at_edge(event)):
            self.at_end = False
        return True

    def _at_edge(self, event: ft.OnScrollEvent) -> bool:
        if self.listing.reverse:
            return event.pixels <= 1.0
        return event.pixels >= event.max_scroll_extent - 1.0

    def _take_reader_ownership(self, *, unmarked: bool = False) -> None:
        self._program = None
        self._unmarked_reader = unmarked
        self.supersede()

    def _moving_away(self, direction: ft.ScrollDirection) -> bool:
        return direction == (
            ft.ScrollDirection.REVERSE if self.listing.reverse else ft.ScrollDirection.FORWARD
        )

    def remember(self, event) -> None:
        self.offset = float(event.pixels)
        self.extent = float(event.max_scroll_extent)
        self.at_end = (
            event.pixels <= SCROLL_END_SLACK
            if self.listing.reverse
            else event.pixels >= event.max_scroll_extent - SCROLL_END_SLACK
        )

    def follow(self) -> None:
        if not self.at_end or self._axis_sync_revision is not None:
            return
        if self._defer_active_follow():
            return
        offset = self.restore_offset
        if offset != self._instant_offset:
            self._request(
                offset,
                wait=not self.listing.reverse,
                duration=HISTORY_FOLLOW_MS if self._instant_offset is None else 0,
            )

    def _defer_active_follow(self) -> bool:
        program = self._program
        if program is not None and program.animated and program.started:
            self._deferred_follow = True
            return True
        return False

    @property
    def restore_offset(self) -> float:
        if self.at_end:
            return 0 if self.listing.reverse else -1
        if self.listing.reverse:
            return min(0.0, self.offset - self.extent) - 1
        return self.offset

    def restore(
        self, *, offset: float | None = None, wait: bool = True, axis_change: bool = False
    ) -> None:
        if self._axis_sync_revision is not None and not axis_change:
            return
        if offset is None:
            offset = self.restore_offset
        self._request(offset, wait=wait, duration=0, axis_change=axis_change)

    def _request(
        self, offset: float, *, wait: bool, duration: int, axis_change: bool = False
    ) -> None:
        self._user_direction = ft.ScrollDirection.IDLE
        self._unmarked_reader = False
        self.supersede()
        if axis_change:
            self._axis_sync_revision = self._revision
        if duration == 0:
            self._instant_offset = offset
        if (
            self._run(partial(self._scroll, self._revision, offset, wait=wait, duration=duration))
            is None
        ):
            self._instant_offset = None
            self._axis_sync_revision = None

    async def _scroll(self, revision: int, offset: float, *, wait: bool, duration: int) -> None:
        if revision != self._revision:
            return
        if wait:
            delay = asyncio.get_running_loop().create_future()
            self._delay = delay
            try:
                await asyncio.wait_for(delay, SCROLL_RESTORE_DELAY_S)
            except TimeoutError:
                pass
            finally:
                if self._delay is delay:
                    self._delay = None
        if revision != self._revision:
            return
        if duration and self._defer_active_follow():
            return
        self._instant_offset = None
        if not self.at_end:
            self.offset = max(0.0, self.extent + offset + 1 if offset < 0 else offset)
        self._program = program = _ProgramScroll(offset, bool(duration), self.listing.reverse)
        try:
            await self.listing.scroll_to(offset=offset, duration=duration, curve=SCROLL_CURVE)
        except AssertionError, RuntimeError, TimeoutError:
            if self._program is program:
                self._program = None
            return
        finally:
            if self._axis_sync_revision == revision:
                self._axis_sync_revision = None


class _ChatFollow:
    def __init__(self, listing: ft.Column, run: Callable[[Callable[[], object]], object]) -> None:
        self._listing = listing
        self._run = run
        self._motion = motion.MotionScope()
        self._following = True
        self._extent: float | None = None
        self._repair: int | None = None

    def reset(self) -> None:
        self._stop()
        self._following = True
        self._extent = None

    def _stop(self) -> None:
        self._following = False
        self._repair = None
        self._motion.reset(update=False)

    def observe(self, event: ft.OnScrollEvent) -> None:
        if event.event_type == ft.ScrollType.USER:
            if event.direction == ft.ScrollDirection.FORWARD:
                self._stop()
            return
        if event.event_type != ft.ScrollType.UPDATE or not event.scroll_delta:
            return
        previous_extent = self._extent
        self._extent = event.max_scroll_extent
        remaining = self._extent - event.pixels
        if event.scroll_delta < -0.5:
            if remaining <= 0.5 and self._following and self._repair is None:
                self._repair = CHAT_FOLLOW.duration
            elif remaining > 0.5 and (previous_extent is None or self._extent >= previous_extent):
                self._stop()
        elif event.scroll_delta > 0 and remaining <= SCROLL_END_SLACK:
            self._following = True
            if self._repair:
                self._repair = None
                self._motion.reset(update=False)

    def changed(self, page: object, *, shrank: bool = False) -> None:
        if not self._following:
            return
        if shrank:
            self._motion.reset(update=False)
            self._repair = 0
        if self._repair is not None and not self._motion.pending("repair"):
            self._motion.later(page, SCROLL_RESTORE_DELAY_S, self._dispatch, key="repair")

    def _dispatch(self) -> None:
        duration = self._repair
        if duration is not None:
            self._repair = CHAT_FOLLOW.duration
            self._run(partial(self._scroll, self._motion.epoch, duration))

    async def _scroll(self, epoch: int, duration: int) -> None:
        if epoch != self._motion.epoch:
            return
        try:
            await self._listing.scroll_to(offset=-1, duration=duration, curve=SCROLL_CURVE)
        except AssertionError, RuntimeError, TimeoutError:
            return


@dataclass(slots=True)
class _AssistantRow:
    control: ft.Container
    lines: tuple[str, ...] = ()

    @property
    def bubbles(self) -> list[ft.Container]:
        return self.control.content.controls


@dataclass(slots=True)
class _HistoryEntry:
    model: HistoryRow
    control: ft.Container
    texts: ft.Column
    time: ft.Text
    translations: dict[TranslationTarget, ft.Container]
    source: ft.Container | None = None


class AgentChatView(ft.Row):
    def __init__(self, owner: AgentChatPort, hooks: AgentChatHooks | None = None) -> None:
        self._owner = owner
        self._hooks = hooks or AgentChatHooks()
        self._unsubscribe: Callable[[], None] | None = None
        self._snapshot = owner.snapshot
        self._history_open = False
        self._key_entry_step: set[str] = set()
        self._dismissed: set[str] = set()
        self._turn_lines: dict[int, str] = {}
        self._pending_lines: list[str] = []
        self._left_key: str | None = None
        self._displayed: set[str] = set()
        self._action_pending = False
        self._key_failed: set[str] = set()
        self._dictation = _Dictation()
        self._chat_items: list[ChatItem] = []
        self._chat_rows: dict[ChatItem, ft.Control] = {}
        self._assistant_rows: dict[str, _AssistantRow] = {}
        self._chat_pending: deque[_AssistantRow] = deque()
        self._chat_next_reveal = -inf
        self._chat_motion = motion.MotionScope()
        self._chat_revision = 0
        self._split_assistant = cache(assistant_lines)
        self._input_edits = 0

        self._history_tile = PowerButton("HISTORY", ft.Icons.FORUM, self._open_history)
        self._folder_tile = PowerButton("FOLDER", ft.Icons.FOLDER, self._open_folder)
        self._new_tile = PowerButton("NEW", ft.Icons.REFRESH, self._new_conversation)
        self._voice_tile = PowerButton("VOICE", ft.Icons.MIC, self._toggle_voice)
        self._home = ft.Column(
            [
                ft.Row(
                    [self._history_tile, self._folder_tile],
                    expand=True,
                    spacing=12,
                    vertical_alignment=ft.CrossAxisAlignment.STRETCH,
                ),
                ft.Row(
                    [self._new_tile, self._voice_tile],
                    expand=True,
                    spacing=12,
                    vertical_alignment=ft.CrossAxisAlignment.STRETCH,
                ),
            ],
            expand=True,
            spacing=12,
            key="home",
        )
        self._switcher = ft.AnimatedSwitcher(
            self._home,
            duration=200,
            reverse_duration=200,
            switch_in_curve=ft.AnimationCurve.EASE_OUT,
            switch_out_curve=ft.AnimationCurve.EASE_OUT,
            transition=ft.AnimatedSwitcherTransition.FADE,
            expand=True,
        )
        self._messages = ft.Column(
            spacing=18 - USER_RISE,
            scroll=ft.ScrollMode.AUTO,
            auto_scroll=True,
            auto_scroll_animation=CHAT_FOLLOW,
            on_scroll=self._chat_scrolled,
            horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
            expand=True,
        )
        self._chat_follow = _ChatFollow(self._messages, self._run)
        self._history_content = ft.Column(
            spacing=14 - HISTORY_RISE, tight=True, on_size_change=self._history_resized
        )
        self._history_list = ft.ListView(
            [self._history_content],
            expand=True,
            build_controls_on_demand=False,
            padding=0,
            scroll_interval=-1,
            on_scroll=self._history_scrolled,
            on_size_change=self._history_viewport_resized,
        )
        self._history_scroll = _ScrollMemory(self._history_list, self._run)
        self._history_projection: list[HistoryRow] = []
        self._history_end = 0
        self._history_limit = HISTORY_PAGE_ROWS
        self._history_min_rows = HISTORY_PAGE_ROWS
        self._history_content_height: float | None = None
        self._history_viewport_height: float | None = None
        self._history_layout_restore: float | None = None
        self._history_keys: tuple[HistoryRow, ...] = ()
        self._history_rows: dict[str, _HistoryEntry] = {}
        self._history_motion = motion.MotionScope()
        self._history_revision = 0
        self._history_panel: ft.Container | None = None
        self._history_back: ft.Container | None = None
        self._unsubscribe_history: Callable[[], None] | None = None
        self._history_refresh_waiter: asyncio.Future[None] | None = None
        self._history_refresh_pending = False
        self._last_history_refresh = float("-inf")
        self._mounted = False
        self._input = ft.TextField(
            border_radius=16,
            border_color=COLOR_DIVIDER,
            focused_border_color=COLOR_PRIMARY,
            bgcolor=COLOR_WINDOW_BACKGROUND,
            hover_color=COLOR_WINDOW_BACKGROUND,
            text_size=20,
            content_padding=ft.Padding.symmetric(horizontal=18, vertical=18),
            expand=True,
            on_change=self._input_changed,
            on_submit=self._submit,
        )
        chat = ft.Container(
            content=ft.Column(
                [
                    ft.Container(
                        content=ft.SelectionArea(content=self._messages, expand=True),
                        padding=ft.Padding(24, 24, 24, 24 - USER_RISE),
                        expand=True,
                    ),
                    ft.Container(
                        content=ft.Row([self._input]),
                        padding=ft.Padding.only(left=24, right=24, bottom=24, top=12),
                    ),
                ],
                expand=True,
                spacing=0,
            ),
            bgcolor=COLOR_SURFACE,
            border_radius=16,
            expand=True,
        )
        super().__init__(
            controls=[ft.Container(content=self._switcher, width=LEFT_WIDTH), chat],
            expand=True,
            spacing=12,
            vertical_alignment=ft.CrossAxisAlignment.STRETCH,
        )
        self._render(self._snapshot)

    def did_mount(self) -> None:
        self._mounted = True
        self._unsubscribe = self._owner.observe(self._render)
        self._observe_history()
        if self._history_open and self._left_key == "history":
            self._history_card()
        self._render(self._owner.snapshot, entering=True)

    def will_unmount(self) -> None:
        self._mounted = False
        self._chat_motion.reset(update=False)
        self._chat_pending.clear()
        self._chat_follow.reset()
        self._retire_history_work(update=False)
        self._stop_observing_history()
        if self._unsubscribe is not None:
            self._unsubscribe()
        self._unsubscribe = None
        self._stop_dictation(send=False)

    def use_owner(self, owner: AgentChatPort) -> None:
        if owner is self._owner:
            return
        if self._unsubscribe is not None:
            self._unsubscribe()
            self._unsubscribe = None
        self._owner = owner
        self._split_assistant.cache_clear()
        if self._mounted:
            self._unsubscribe = owner.observe(self._render)
        self._render(owner.snapshot, entering=True)

    # Rendering

    def _render(self, snapshot: AgentChatSnapshot, *, entering: bool = False) -> None:
        previous = self._snapshot
        self._snapshot = snapshot
        self._record_turn_line(snapshot)
        self._render_chat(previous, snapshot, entering=entering)
        self._render_left(snapshot)
        unavailable = not snapshot.enabled or snapshot.phase == "closed"
        self._input.disabled = unavailable
        self._voice_tile.disabled = unavailable
        self._new_tile.disabled = unavailable
        update_control_if_mounted(self)

    def _record_turn_line(self, snapshot: AgentChatSnapshot) -> None:
        if snapshot.busy:
            return
        index = last_reply_index(snapshot)
        if index is None or index in self._turn_lines:
            return
        parts = list(self._pending_lines)
        done = done_status(snapshot.tool_results)
        if done:
            parts.append(done)
        if parts:
            self._turn_lines[index] = " · ".join(parts)
        self._pending_lines.clear()

    def _render_chat(
        self, previous: AgentChatSnapshot, snapshot: AgentChatSnapshot, *, entering: bool
    ) -> None:
        items = chat_items(
            snapshot, turn_lines=self._turn_lines, sentence_splitter=self._split_assistant
        )
        if items == self._chat_items and not entering:
            return
        self._chat_items = items
        self._chat_revision += 1
        self._chat_motion.cancel("sentences")
        page = control_page(self) if self._mounted and not entering else None
        loop = getattr(page, "loop", None)
        appended = snapshot.messages[len(previous.messages) :]
        submitted = {
            f"user:{i}"
            for i, message in enumerate(appended, len(previous.messages))
            if message.role == "user"
        }
        reset = len(snapshot.messages) < len(previous.messages) or any(
            message.role == "notice" and message.text in RESET_SEPARATORS for message in appended
        )
        immediate = loop is None or loop.is_closed() or bool(submitted) or reset
        if immediate:
            self._chat_motion.reset()
            self._chat_next_reveal = -inf
        if reset:
            self._history_motion.reset()
        old_rows = self._assistant_rows
        handoff = response_handoff(previous, snapshot)
        if handoff is not None:
            live_key, committed_key = handoff
            live = old_rows.pop(live_key, None)
            if live is not None:
                old_rows[committed_key] = live
        static_rows = {}
        assistant_rows = {}
        controls = []
        pending = deque()
        shrank = False
        for item in items:
            if item.kind == "assistant":
                row = old_rows.pop(item.key, None)
                if row is None:
                    control = ft.Container(
                        content=ft.Column(
                            spacing=0, horizontal_alignment=ft.CrossAxisAlignment.START
                        ),
                        padding=ft.Padding.only(right=BUBBLE_GAP),
                        animate_opacity=FADE,
                        key=item.key.replace("assistant:live:", "response:", 1),
                    )
                    row = _AssistantRow(control)
                row.control.opacity = 0.35 if item.archived else 1.0
                visible = len(row.bubbles)
                self._sync_assistant(row, item.lines)
                shrank |= len(row.bubbles) < visible
                if immediate or item.archived:
                    while len(row.bubbles) < len(row.lines):
                        self._reveal_sentence(row)
                elif len(row.bubbles) < len(row.lines):
                    if not row.bubbles:
                        self._reveal_sentence(row, page=page)
                        self._chat_next_reveal = loop.time() + ASSISTANT_CADENCE_S
                    if len(row.bubbles) < len(row.lines):
                        pending.append(row)
                assistant_rows[item.key] = row
                controls.append(row.control)
            else:
                control = self._chat_rows.pop(item, None)
                if control is None:
                    control = self._chat_control(item)
                    if item.key in submitted and loop is not None and not loop.is_closed():
                        self._enter(
                            control, USER_RISE, USER_ENTER, page=page, scope=self._chat_motion
                        )
                static_rows[item] = control
                controls.append(control)
        for row in old_rows.values():
            shrank |= bool(row.bubbles)
            for bubble in row.bubbles:
                motion.cancel(bubble, update=False)
        for control in self._chat_rows.values():
            motion.cancel(control, update=False)
        self._assistant_rows = assistant_rows
        self._chat_rows = static_rows
        self._chat_pending = pending
        self._messages.controls = controls
        if pending:
            self._drain_chat(self._chat_revision, update=False)
        if page is not None:
            self._chat_follow.changed(page, shrank=shrank)

    def _chat_scrolled(self, event: ft.OnScrollEvent) -> None:
        ft.context.disable_auto_update()
        if self._mounted:
            self._chat_follow.observe(event)

    def _drain_chat(self, revision: int, *, update: bool = True) -> None:
        if not self._mounted or revision != self._chat_revision:
            return
        page = control_page(self)
        if page is None:
            return
        now = page.loop.time()
        if self._chat_pending and now >= self._chat_next_reveal:
            row = self._chat_pending[0]
            self._reveal_sentence(row, page=page)
            self._chat_next_reveal = now + ASSISTANT_CADENCE_S
            if len(row.bubbles) == len(row.lines):
                self._chat_pending.popleft()
            if update:
                update_control_if_mounted(row.control.content)
                self._chat_follow.changed(page)
        if self._chat_pending:
            self._chat_motion.later(
                page,
                self._chat_next_reveal - page.loop.time(),
                partial(self._drain_chat, revision),
                key="sentences",
            )

    def _sync_assistant(self, row: _AssistantRow, lines: tuple[str, ...]) -> None:
        if row.lines == lines:
            return
        previous = row.lines
        row.lines = lines
        if len(row.bubbles) > len(lines):
            for bubble in row.bubbles[len(lines) :]:
                motion.cancel(bubble, update=False)
            del row.bubbles[len(lines) :]
            if row.bubbles:
                row.bubbles[-1].content.border_radius = self._assistant_radius(
                    len(lines) == 1, True
                )
        for i, bubble in enumerate(row.bubbles):
            if previous[i] != lines[i]:
                bubble.content.content.value = lines[i]

    def _reveal_sentence(self, row: _AssistantRow, *, page: object | None = None) -> None:
        position = len(row.bubbles)
        if position:
            row.bubbles[-1].content.border_radius = self._assistant_radius(position == 1, False)
        bubble = self._assistant_bubble(row.lines[position], first=position == 0)
        if page is not None:
            self._enter(bubble, ASSISTANT_RISE, ASSISTANT_ENTER, page=page, scope=self._chat_motion)
        row.bubbles.append(bubble)

    @staticmethod
    def _enter(
        control: ft.Container,
        rise: float,
        animation: ft.Animation,
        *,
        page: object,
        scope: motion.MotionScope,
        delay: float = 0.0,
    ) -> None:
        motion.shift_in(control, dy=rise, animation=animation, delay=delay, page=page, scope=scope)

    @staticmethod
    def _entrance_wrap(control: ft.Control, rise: float) -> ft.Container:
        return ft.Container(
            content=control,
            padding=ft.Padding.only(bottom=rise),
            animate=motion.INSTANT,
            opacity=1.0,
            animate_opacity=motion.INSTANT,
        )

    @staticmethod
    def _assistant_radius(first: bool, last: bool) -> ft.BorderRadius:
        return ft.BorderRadius.only(
            top_left=22 if first else 8,
            top_right=22,
            bottom_right=22,
            bottom_left=22 if last else 8,
        )

    def _assistant_bubble(self, line: str, *, first: bool, last: bool = True) -> ft.Container:
        bubble = ft.Container(
            content=ft.Text(line, size=19, color=COLOR_ON_BACKGROUND),
            bgcolor=COLOR_WINDOW_BACKGROUND,
            padding=ft.Padding(18, 13, 18, 13 + USER_RISE - ASSISTANT_RISE),
            border_radius=self._assistant_radius(first, last),
            border=ft.Border.only(bottom=ft.BorderSide(1, COLOR_DIVIDER)),
        )
        return self._entrance_wrap(bubble, ASSISTANT_RISE)

    def _chat_control(self, item: ChatItem) -> ft.Container:
        opacity = 0.35 if item.archived else 1.0
        if item.kind == "user":
            row = ft.Row(
                [
                    ft.Container(width=BUBBLE_GAP),
                    ft.Container(
                        content=ft.Text(
                            item.lines[0],
                            size=19,
                            color=COLOR_ON_PRIMARY_CONTAINER,
                        ),
                        bgcolor=COLOR_PRIMARY_CONTAINER,
                        padding=ft.Padding.symmetric(horizontal=18, vertical=13),
                        border_radius=ft.BorderRadius.only(
                            top_left=22, top_right=22, bottom_left=22, bottom_right=8
                        ),
                        expand=True,
                        expand_loose=True,
                    ),
                ],
                alignment=ft.MainAxisAlignment.END,
            )
            wrapper = self._entrance_wrap(row, USER_RISE)
            wrapper.opacity = opacity
            wrapper.key = item.key
            return wrapper
        if item.kind == "greeting":
            return ft.Container(
                content=ft.Column(
                    [
                        self._assistant_bubble(line, first=i == 0, last=i == len(item.lines) - 1)
                        for i, line in enumerate(item.lines)
                    ],
                    spacing=0,
                    horizontal_alignment=ft.CrossAxisAlignment.START,
                ),
                padding=ft.Padding.only(right=BUBBLE_GAP),
                opacity=opacity,
                animate_opacity=FADE,
                key=item.key,
            )
        if item.kind == "status":
            row: list[ft.Control] = []
            if item.busy:
                row.append(
                    ft.ProgressRing(
                        width=18.5,
                        height=18.5,
                        stroke_width=2.5,
                        stroke_align=-1,
                        color=COLOR_PRIMARY,
                    )
                )
            row.append(ft.Text(item.lines[0], size=16, color=COLOR_NEUTRAL, expand=True))
            content = ft.Row(row, spacing=8)
        else:
            content = ft.Row(
                [
                    ft.Text(
                        item.lines[0],
                        size=16,
                        color=COLOR_NEUTRAL,
                        text_align=ft.TextAlign.CENTER,
                        expand=True,
                    )
                ],
            )
        return ft.Container(
            content=content,
            opacity=opacity,
            key=item.key,
            padding=ft.Padding.only(bottom=USER_RISE),
        )

    def _render_left(self, snapshot: AgentChatSnapshot) -> None:
        view = select_left(
            snapshot,
            history_open=self._history_open,
            key_entry_step=self._key_entry_step,
            dismissed=self._dismissed,
        )
        key = view.key
        if view.kind == "change":
            key = f"{key}:{self._action_pending}"
        if view.kind == "key_entry" and view.secure_request is not None:
            key = f"{key}:{view.secure_request.status}:{view.secure_request.id in self._key_failed}"
        if key == self._left_key:
            return
        if self._left_key == "history":
            self._retire_history_work()
        self._left_key = key
        content = self._left_control(view, snapshot)
        self._switcher.content = ft.Container(content=content, key=key, expand=True)
        self._acknowledge_display(view)

    def _acknowledge_display(self, view: LeftView) -> None:
        if view.kind in {"key_create", "account"} and view.setup_action is not None:
            identity = f"setup:{view.setup_action.id}"
            if identity not in self._displayed and not view.setup_action.displayed:
                self._displayed.add(identity)
                self._owner.mark_setup_action_displayed(view.setup_action.id)
        if view.kind in {"key_create", "key_entry"} and view.secure_request is not None:
            identity = f"secure:{view.secure_request.id}"
            if identity not in self._displayed and not view.secure_request.displayed:
                self._displayed.add(identity)
                self._owner.mark_secure_entry_displayed(view.secure_request.id)
        if view.kind == "report" and view.report is not None:
            identity = f"report:{view.report.id}"
            if identity not in self._displayed and not view.report.displayed:
                self._displayed.add(identity)
                self._owner.mark_report_displayed(view.report.id)

    def _left_control(self, view: LeftView, snapshot: AgentChatSnapshot) -> ft.Control:
        if view.kind == "home":
            return self._home
        if view.kind == "history":
            return self._history_card()
        if view.kind == "change" and view.confirmation is not None:
            card = {**view.confirmation, "previous": snapshot.confirmation_previous or {}}
            return self._change_card(card)
        if view.kind == "key_create" and view.setup_action is not None:
            action = view.setup_action
            return self._tap_card(
                [self._value_block(provider_label(action.provider), t("agent_chat.key.create"))],
                on_tap=lambda: self._open_key_console(view),
                on_back=lambda: self._leave_key_create(view),
            )
        if view.kind == "key_entry" and view.secure_request is not None:
            return self._key_entry_card(view)
        if view.kind == "report" and view.report is not None:
            return self._report_card(view)
        if view.kind == "account" and view.setup_action is not None:
            action = view.setup_action
            value = t(
                "agent_chat.account.usage"
                if action.kind == "public_usage"
                else "agent_chat.account.login"
            )
            return self._tap_card(
                [self._value_block(provider_label(action.provider), value)],
                on_tap=lambda: self._activate_account(action.id),
                on_back=lambda: self._dismiss(f"account:{action.id}"),
            )
        return self._home

    # Card building blocks

    def _back_button(self, on_back: Callable[[], None]) -> ft.Control:
        text = ft.Text(t("agent_chat.back"), size=20, color=COLOR_SECONDARY)

        def hover(event) -> None:
            text.color = COLOR_PRIMARY if is_hover_active(event) else COLOR_SECONDARY
            update_control_if_mounted(text)

        return ft.Container(
            content=text,
            height=BACK_HEIGHT,
            padding=ft.Padding.symmetric(horizontal=8),
            alignment=ft.Alignment.CENTER_LEFT,
            on_click=lambda _event: on_back(),
            on_hover=hover,
        )

    def _option(self, text: str, *, size: int = 28) -> ft.Text:
        return ft.Text(text, size=size, color=COLOR_SECONDARY, text_align=ft.TextAlign.CENTER)

    def _value(self, text: str, *, size: int = 48, max_lines: int | None = None) -> ft.Text:
        return ft.Text(
            text,
            size=size,
            color=COLOR_ON_BACKGROUND,
            text_align=ft.TextAlign.CENTER,
            max_lines=max_lines,
            overflow=ft.TextOverflow.ELLIPSIS if max_lines else None,
        )

    def _value_block(self, option: str, value: str) -> ft.Control:
        return ft.Column(
            [self._option(option), ft.Container(height=20), self._value(value)],
            spacing=0,
            horizontal_alignment=ft.CrossAxisAlignment.CENTER,
        )

    def _panel(self, controls: list[ft.Control]) -> ft.Container:
        return ft.Container(
            content=ft.Column(controls, spacing=PANEL_GAP, expand=True),
            bgcolor=COLOR_SURFACE,
            border_radius=16,
            padding=24,
            expand=True,
            scale=1.0,
            animate_scale=HOVER,
        )

    def _tap_card(
        self,
        body: list[ft.Control],
        *,
        on_tap: Callable[[], None] | None,
        on_back: Callable[[], None],
        busy: bool = False,
        gap: int = 56,
    ) -> ft.Control:
        values = [
            control
            for block in body
            for control in _texts(block)
            if control.color == COLOR_ON_BACKGROUND
        ]
        arrows = [control for block in body for control in _icons(block)]
        zone = ft.Container(
            content=ft.Column(
                body,
                spacing=gap,
                alignment=ft.MainAxisAlignment.CENTER,
                horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                expand=True,
            ),
            expand=True,
            alignment=ft.Alignment.CENTER,
            padding=ft.Padding.only(bottom=BACK_OFFSET),
        )
        panel = self._panel([self._back_button(on_back), zone])
        if on_tap is None or busy:
            return panel

        hovered = [False]

        def rest() -> float:
            return 1.02 if hovered[0] else 1.0

        def hover(event) -> None:
            active = is_hover_active(event)
            hovered[0] = active
            panel.scale = rest()
            for value in values:
                value.color = COLOR_PRIMARY if active else COLOR_ON_BACKGROUND
            for arrow in arrows:
                arrow.color = COLOR_PRIMARY if active else COLOR_SECONDARY
            update_control_if_mounted(panel)

        zone.on_hover = hover
        zone.on_tap_down = lambda _event: press(panel, rest=rest, animation=HOVER)
        zone.on_click = lambda _event: on_tap()
        return panel

    def _arrow(self, size: int = 44) -> ft.Icon:
        return ft.Icon(ft.Icons.ARROW_DOWNWARD, size=size, color=COLOR_SECONDARY)

    # Cards

    def _change_card(self, card: dict) -> ft.Control:
        blocks = change_blocks(card)
        card_id = card["id"]
        if len(blocks) <= 1:
            block = blocks[0] if blocks else None
            body: list[ft.Control] = []
            if block is not None:
                body = [
                    ft.Column(
                        [
                            self._option(block.label),
                            ft.Container(height=20),
                            self._value(block.before or "—"),
                        ],
                        spacing=0,
                        horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                    ),
                    self._arrow(),
                    self._value(
                        block.after,
                        size=24 if block.long_text else 48,
                        max_lines=2 if block.long_text else None,
                    ),
                ]
            return self._tap_card(
                body,
                on_tap=lambda: self._confirm(card_id, True),
                on_back=lambda: self._confirm(card_id, False),
                busy=self._action_pending,
            )
        stacked: list[ft.Control] = []
        for position, block in enumerate(blocks):
            column = ft.Column(
                [
                    self._option(block.label),
                    self._value(block.before or "—", size=36),
                    self._arrow(36),
                    self._value(
                        block.after,
                        size=24 if block.long_text else 36,
                        max_lines=2 if block.long_text else None,
                    ),
                ],
                spacing=12,
                horizontal_alignment=ft.CrossAxisAlignment.CENTER,
            )
            if position:
                column = ft.Container(
                    content=column,
                    border=ft.Border.only(top=ft.BorderSide(1, COLOR_DIVIDER)),
                    padding=ft.Padding.only(top=40),
                )
            stacked.append(column)
        return self._tap_card(
            stacked,
            on_tap=lambda: self._confirm(card_id, True),
            on_back=lambda: self._confirm(card_id, False),
            busy=self._action_pending,
            gap=0,
        )

    def _key_entry_card(self, view: LeftView) -> ft.Control:
        request = view.secure_request
        assert request is not None
        failed = request.id in self._key_failed or request.status == "failed"
        field = ft.TextField(
            password=True,
            width=LEFT_WIDTH - 48,
            border_radius=16,
            border_width=2,
            border_color=COLOR_ERROR if failed else COLOR_DIVIDER,
            focused_border_color=COLOR_ERROR if failed else COLOR_PRIMARY,
            bgcolor=COLOR_WINDOW_BACKGROUND,
            hover_color=COLOR_WINDOW_BACKGROUND,
            text_size=24,
            height=80,
            content_padding=ft.Padding.symmetric(horizontal=20, vertical=22),
            disabled=request.status == "verifying",
        )

        async def blur(_event) -> None:
            value = field.value or ""
            if value.strip():
                await self._submit_key(request.id, request.provider, value)

        field.on_blur = blur
        field.on_submit = blur
        body = ft.Column(
            [self._option(t("agent_chat.key.label")), ft.Container(height=20), field],
            spacing=0,
            alignment=ft.MainAxisAlignment.CENTER,
            horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
            expand=True,
        )
        panel = self._panel(
            [
                self._back_button(lambda: self._leave_key_entry(view)),
                ft.Container(
                    content=body,
                    expand=True,
                    alignment=ft.Alignment.CENTER,
                    padding=ft.Padding.only(bottom=BACK_OFFSET),
                ),
            ]
        )
        return panel

    def _report_card(self, view: LeftView) -> ft.Control:
        offer = view.report
        assert offer is not None
        dismiss = lambda: self._dismiss(f"report:{offer.id}")  # noqa: E731
        if offer.status == "sending":
            return self._tap_card(
                [self._value_block(t("agent_chat.report.option"), t("agent_chat.report.sending"))],
                on_tap=None,
                on_back=dismiss,
                busy=True,
            )
        if offer.status == "sent":
            ticket = ft.Text(
                offer.ticket or "", size=24, color=COLOR_SECONDARY, text_align=ft.TextAlign.CENTER
            )
            return self._tap_card(
                [
                    ft.Column(
                        [
                            ticket,
                            ft.Container(height=20),
                            self._value(t("agent_chat.report.contact")),
                        ],
                        spacing=0,
                        horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                    )
                ],
                on_tap=lambda: webbrowser.open(X_CONTACT_URL),
                on_back=dismiss,
            )
        if offer.status == "failed":
            return self._tap_card(
                [self._value_block(t("agent_chat.report.failed"), t("agent_chat.report.retry"))],
                on_tap=lambda: self._send_report(offer.id),
                on_back=dismiss,
            )
        return self._tap_card(
            [self._value_block(t("agent_chat.report.option"), t("agent_chat.report.send"))],
            on_tap=lambda: self._send_report(offer.id),
            on_back=lambda: self._reject_report(offer.id),
        )

    def _history_card(self) -> ft.Control:
        if self._history_panel is None or self._history_back is None:
            self._history_back = self._back_button(self._close_history)
            self._history_panel = self._panel(
                [self._history_back, ft.SelectionArea(content=self._history_list, expand=True)]
            )
            self._history_panel.padding = ft.Padding(24, 24, 24, 24 - HISTORY_RISE)
        back_text = self._history_back.content
        if isinstance(back_text, ft.Text):
            back_text.value = t("agent_chat.back")
            back_text.color = COLOR_SECONDARY
        if self._history_scroll.at_end:
            self._history_limit = self._history_min_rows
        self._refresh_history(entering=True)
        return self._history_panel

    def _refresh_history(self, *, entering: bool = False) -> None:
        if entering:
            self._retire_history_work()
        page = (
            control_page(self)
            if not entering and self._mounted and self._history_scroll.at_end
            else None
        )
        prior_keys = {row.key for row in self._history_projection} if page is not None else None
        previous = self._history_keys
        reverse = self._history_list.reverse
        restore_offset = self._history_scroll.restore_offset
        history_owner = self._hooks.conversation_history
        history = [
            row
            for row in history_rows(history_owner.conversation_records if history_owner else ())
            if row.source or row.translations or row.failed
        ]
        end = len(history)
        if self._history_scroll.at_end or not history:
            self._history_list.reverse = end > HISTORY_PAGE_ROWS
        elif not reverse:
            end = min(end, self._history_limit)
        elif previous:
            surviving_end = next(
                (i + 1 for i in range(end - 1, -1, -1) if history[i].key in self._history_rows),
                0,
            )
            end = max(surviving_end, min(end, self._history_min_rows))
        self._history_projection = history
        self._history_end = end
        changed = self._show_history_window(page=page, prior_keys=prior_keys)
        changed = changed or reverse != self._history_list.reverse
        if not entering and not changed:
            return
        self._history_layout_restore = None
        current = self._history_keys
        same_oldest = previous and current and previous[0].key == current[0].key
        same_latest = previous and current and previous[-1].key == current[-1].key
        if self._history_scroll.at_end:
            if entering:
                self._history_scroll.restore(axis_change=reverse != self._history_list.reverse)
            else:
                self._follow_history_latest(previous_reverse=reverse)
            return
        if not same_oldest and not same_latest:
            restore_offset = -1 if self._history_list.reverse else 0
        elif not same_oldest:
            restore_offset = self._history_scroll.offset
        if entering:
            self._history_scroll.restore(
                offset=restore_offset, axis_change=reverse != self._history_list.reverse
            )
        else:
            if same_oldest and self._history_list.reverse:
                self._history_layout_restore = restore_offset
            update_control_if_mounted(self._history_list)
            if not same_oldest and not same_latest:
                self._history_scroll.restore(
                    offset=restore_offset, axis_change=reverse != self._history_list.reverse
                )

    def _history_resized(self, event: ft.LayoutSizeChangeEvent) -> None:
        if not self._mounted:
            return
        extent = self._history_scroll.extent
        self._history_content_height = event.height
        self._measure_history_extent()
        offset = self._history_layout_restore
        self._history_layout_restore = None
        if self._left_key != "history":
            return
        if offset is not None and extent != self._history_scroll.extent:
            self._history_scroll.restore(offset=offset, wait=False)
        elif (
            not self._history_list.reverse
            and self._history_end < len(self._history_projection)
            and self._history_scroll.extent < extent
            and self._history_scroll.offset >= self._history_scroll.extent
        ):
            self._catch_up_history()

    def _measure_history_extent(self) -> None:
        content = self._history_content_height
        viewport = self._history_viewport_height
        if content is not None and viewport is not None:
            self._history_scroll.extent = max(0.0, content - viewport)

    def _history_viewport_resized(self, event: ft.LayoutSizeChangeEvent) -> None:
        if not self._mounted:
            return
        self._history_viewport_height = event.height
        self._measure_history_extent()
        if self._left_key != "history":
            return
        self._history_min_rows = max(
            HISTORY_PAGE_ROWS, int(event.height // HISTORY_MIN_ROW_HEIGHT) + 2
        )
        self._history_limit = max(self._history_limit, self._history_min_rows)
        end = self._history_end
        self._history_end = max(end, min(len(self._history_projection), self._history_min_rows))
        if self._show_history_window():
            update_control_if_mounted(self._history_list)
            if self._history_list.reverse and self._history_end > end:
                self._history_scroll.restore()

    def _history_scrolled(self, event: ft.OnScrollEvent) -> None:
        ft.context.disable_auto_update()
        if not self._mounted or not self._history_open or self._left_key != "history":
            return
        was_following = self._history_scroll.at_end
        if not self._history_scroll.observe(event):
            return
        self._history_layout_restore = None
        if was_following and not self._history_scroll.at_end:
            self._history_motion.reset()
        if event.scroll_delta is None:
            return
        self._history_viewport_height = event.viewport_dimension
        reverse = self._history_list.reverse
        total = len(self._history_projection)
        if self._history_scroll.at_end and (
            self._history_end < total or (not reverse and total > HISTORY_PAGE_ROWS)
        ):
            self._catch_up_history()
        elif (
            reverse
            and event.scroll_delta > 0
            and self._history_limit < self._history_end
            and event.max_scroll_extent - event.pixels <= event.viewport_dimension
        ):
            self._history_limit += HISTORY_PAGE_ROWS
            if self._show_history_window():
                update_control_if_mounted(self._history_list)

    def _catch_up_history(self) -> None:
        reverse = self._history_list.reverse
        self._history_end = len(self._history_projection)
        self._history_list.reverse = self._history_end > HISTORY_PAGE_ROWS
        self._history_scroll.at_end = True
        self._show_history_window()
        self._follow_history_latest(previous_reverse=reverse)

    def _follow_history_latest(self, *, previous_reverse: bool) -> None:
        update_control_if_mounted(self._history_list)
        if self._history_list.reverse == previous_reverse:
            self._history_scroll.follow()
        else:
            self._history_scroll.restore(wait=False, axis_change=True)

    def _show_history_window(
        self, *, page: object | None = None, prior_keys: set[str] | None = None
    ) -> bool:
        end = self._history_end
        start = max(0, end - self._history_limit) if self._history_list.reverse else 0
        keys = tuple(self._history_projection[start:end])
        if keys == self._history_keys:
            return False
        self._history_keys = keys
        rows = {}
        controls = []
        entrances: list[tuple[ft.Container, float]] = []
        old_rows = self._history_rows
        for row in keys:
            entry = old_rows.pop(row.key, None)
            if entry is None:
                entry = self._history_row(row)
                if prior_keys is not None and row.key not in prior_keys:
                    entrances.append((entry.control, HISTORY_RISE))
            elif entry.model != row:
                self._update_history_entry(entry, row, entrances if page is not None else None)
            rows[row.key] = entry
            controls.append(entry.control)
        for entry in old_rows.values():
            motion.cancel(entry.control, update=False)
            for translation in entry.translations.values():
                motion.cancel(translation, update=False)
        if page is not None and entrances:
            stagger = min(HISTORY_STAGGER_S, HISTORY_REFRESH_S * 0.75 / max(1, len(entrances) - 1))
            for position, (control, rise) in enumerate(entrances):
                self._enter(
                    control,
                    rise,
                    HISTORY_ENTER,
                    page=page,
                    scope=self._history_motion,
                    delay=position * stagger,
                )
        self._history_rows = rows
        self._history_content.controls = controls
        return True

    def _history_row(self, row: HistoryRow) -> _HistoryEntry:
        texts = ft.Column(spacing=0, tight=True)
        time = ft.Text(row.time_label, size=14, color=COLOR_NEUTRAL, selectable=True)
        bubble = ft.Container(
            content=texts,
            bgcolor=COLOR_TRANS_TONAL if row.mine else COLOR_WINDOW_BACKGROUND,
            padding=ft.Padding(16, 12, 16, 12 - HISTORY_TRANSLATION_RISE),
            border_radius=ft.BorderRadius.only(
                top_left=20,
                top_right=20,
                bottom_left=20 if row.mine else 8,
                bottom_right=8 if row.mine else 20,
            ),
            border=None if row.mine else ft.Border.only(bottom=ft.BorderSide(1, COLOR_DIVIDER)),
        )
        side = ft.CrossAxisAlignment.END if row.mine else ft.CrossAxisAlignment.START
        entry = ft.Column(
            [
                bubble,
                ft.Container(
                    time,
                    padding=ft.Padding.symmetric(horizontal=6),
                ),
            ],
            spacing=4,
            tight=True,
            horizontal_alignment=side,
            width=HISTORY_BUBBLE_WIDTH,
        )
        aligned = ft.Row(
            [entry],
            alignment=ft.MainAxisAlignment.END if row.mine else ft.MainAxisAlignment.START,
        )
        wrapper = self._entrance_wrap(aligned, HISTORY_RISE)
        wrapper.key = row.key
        cached = _HistoryEntry(row, wrapper, texts, time, translations={})
        self._update_history_entry(cached, row)
        return cached

    def _update_history_entry(
        self,
        entry: _HistoryEntry,
        row: HistoryRow,
        entrances: list[tuple[ft.Container, float]] | None = None,
    ) -> None:
        texts = []
        if row.source:
            if entry.source is None:
                entry.source = self._history_text(
                    ft.Text(size=16, color=COLOR_DISPLAY_SOURCE), animated=False
                )
            entry.source.content.value = row.source
            entry.source.content.font_family = font_for_language(row.source_language)
            texts.append(entry.source)
        else:
            entry.source = None
        old_translations = entry.translations
        retained = {
            control.content.value: (key, control)
            for key, control in old_translations.items()
            if control.content.value in row.translations
        }
        for key, _ in retained.values():
            del old_translations[key]
        translations = {}
        for candidates, body in zip(row.translation_targets, row.translations, strict=True):
            target = candidates[0]
            match = retained.get(body)
            if match is not None:
                old_key, control = match
                for candidate in candidates:
                    if candidate.key == old_key:
                        target = candidate
                        break
            else:
                control = None
                for candidate in candidates:
                    control = old_translations.pop(candidate.key, None)
                    if control is not None:
                        target = candidate
                        break
            if control is None:
                control = self._history_text(
                    ft.Text(
                        body, size=20, color=COLOR_TRANS_ON if row.mine else COLOR_ON_BACKGROUND
                    ),
                    animated=True,
                )
                if entrances is not None:
                    entrances.append((control, HISTORY_TRANSLATION_RISE))
            control.content.value = body
            control.content.font_family = font_for_language(target.language)
            translations[target.key] = control
        for control in old_translations.values():
            motion.cancel(control, update=False)
        texts.extend(translations.values())
        if row.failed:
            texts.append(
                self._history_text(
                    ft.Text(t("agent.history.translation_failed"), size=17, color=COLOR_TRANS_ON),
                    animated=False,
                )
            )
        entry.translations = translations
        entry.time.value = row.time_label
        entry.texts.controls = texts
        entry.model = row

    def _history_text(self, text: ft.Text, *, animated: bool) -> ft.Container:
        if animated:
            return self._entrance_wrap(text, HISTORY_TRANSLATION_RISE)
        return ft.Container(content=text, padding=ft.Padding.only(bottom=HISTORY_TRANSLATION_RISE))

    def _retire_history_work(self, *, update: bool = True) -> None:
        self._history_revision += 1
        self._history_motion.reset(update=update)
        self._history_scroll.retire()
        self._history_layout_restore = None
        self._history_refresh_pending = False
        waiter = self._history_refresh_waiter
        if waiter is not None and not waiter.done():
            waiter.set_result(None)

    def _observe_history(self) -> None:
        history = self._hooks.conversation_history
        if self._mounted and self._history_open and self._unsubscribe_history is None and history:
            self._unsubscribe_history = history.observe_records(self._schedule_history_refresh)

    def _stop_observing_history(self) -> None:
        if self._unsubscribe_history is not None:
            self._unsubscribe_history()
            self._unsubscribe_history = None

    def _schedule_history_refresh(self) -> None:
        if self._left_key != "history" or self._history_refresh_pending:
            return
        self._history_refresh_pending = True
        if self._run(partial(self._refresh_history_after_change, self._history_revision)) is None:
            self._history_refresh_pending = False

    async def _refresh_history_after_change(self, revision: int) -> None:
        if revision != self._history_revision:
            return
        try:
            loop = asyncio.get_running_loop()
            delay = self._last_history_refresh + HISTORY_REFRESH_S - loop.time()
            if delay > 0:
                waiter = loop.create_future()
                self._history_refresh_waiter = waiter
                try:
                    await asyncio.wait_for(waiter, delay)
                except TimeoutError:
                    pass
                finally:
                    if self._history_refresh_waiter is waiter:
                        self._history_refresh_waiter = None
            if revision == self._history_revision and self._mounted:
                self._last_history_refresh = loop.time()
                self._refresh_history()
        finally:
            if revision == self._history_revision:
                self._history_refresh_pending = False

    # Actions

    def _open_history(self) -> None:
        self._history_open = True
        self._observe_history()
        self._render_left(self._snapshot)
        update_control_if_mounted(self._switcher)

    def _close_history(self) -> None:
        self._history_open = False
        self._stop_observing_history()
        self._render_left(self._snapshot)
        update_control_if_mounted(self._switcher)

    def _open_folder(self) -> None:
        if self._hooks.open_folder is not None:
            self._hooks.open_folder()

    def _new_conversation(self) -> None:
        self._owner.new_conversation()
        self._history_open = False
        self._stop_observing_history()
        self._render(self._owner.snapshot)

    def _dismiss(self, identity: str) -> None:
        self._dismissed.add(identity)
        self._render(self._owner.snapshot)

    def _confirm(self, card_id: str, approved: bool) -> None:
        card = self._owner.snapshot.confirmation
        if self._action_pending or card is None or card.get("id") != card_id:
            return
        self._action_pending = True
        self._render(self._owner.snapshot)

        async def run() -> None:
            try:
                result = await self._owner.confirm(card_id, approved)
                if approved and result.get("status") in {"applied", "degraded"}:
                    changes = result.get("changes")
                    label = applied_label(changes) if isinstance(changes, dict) else None
                    if label:
                        self._pending_lines.append(label)
            finally:
                self._action_pending = False
                self._render(self._owner.snapshot)

        self._run(run)

    def _open_key_console(self, view: LeftView) -> None:
        action = view.setup_action
        if action is None:
            return
        result = self._owner.activate_setup_action(action.id)
        if view.secure_request is not None and result.get("status") == "opened":
            self._key_entry_step.add(view.secure_request.id)
        self._render(self._owner.snapshot)

    def _leave_key_create(self, view: LeftView) -> None:
        if view.secure_request is not None:
            self._owner.cancel_secure_entry(view.secure_request.id)
            self._dismissed.add(f"secure:{view.secure_request.id}")
        if view.setup_action is not None:
            self._dismissed.add(f"setup:{view.setup_action.id}")
        self._render(self._owner.snapshot)

    def _leave_key_entry(self, view: LeftView) -> None:
        request = view.secure_request
        if request is None:
            return
        if view.setup_action is not None and view.setup_action.available:
            self._key_entry_step.discard(request.id)
        else:
            self._owner.cancel_secure_entry(request.id)
            self._dismissed.add(f"secure:{request.id}")
        self._render(self._owner.snapshot)

    async def _submit_key(self, request_id: str, provider: str, value: str) -> None:
        result = await self._owner.submit_secure_entry(request_id, value)
        status = result.get("status")
        if status == "verified":
            self._key_failed.discard(request_id)
            self._snackbar(
                t("snackbar.verification_ok", provider=provider_label(provider)),
                ft.Colors.GREEN_400,
            )
        elif status == "failed":
            self._key_failed.add(request_id)
            request = next(
                (
                    item
                    for item in self._owner.snapshot.secure_entry_requests
                    if item.id == request_id
                ),
                None,
            )
            code = request.code if request is not None and request.code else "verification_failed"
            message = t(code, default=code) if code.startswith("error.") else code
            self._snackbar(t("snackbar.verification_failed", message=message), ft.Colors.RED_400)
        self._render(self._owner.snapshot)

    def _snackbar(self, message: str, color: str) -> None:
        if self._hooks.show_snackbar is not None:
            self._hooks.show_snackbar(message, color)

    def _send_report(self, offer_id: str) -> None:

        async def run() -> None:
            await self._owner.send_report(offer_id)
            self._render(self._owner.snapshot)

        self._run(run)

    def _reject_report(self, offer_id: str) -> None:
        self._owner.reject_report(offer_id)
        self._dismissed.add(f"report:{offer_id}")
        self._render(self._owner.snapshot)

    def _activate_account(self, action_id: str) -> None:
        self._owner.activate_setup_action(action_id)
        self._render(self._owner.snapshot)

    async def _submit(self, _event=None) -> None:
        if self._dictation.active:
            self._stop_dictation(send=False)
        text = self._input.value or ""
        if not text.strip():
            return
        self._input.value = ""
        self._input_edits += 1
        edits = self._input_edits
        update_control_if_mounted(self._input)
        run_control_method(self._input, "focus")
        result = await self._owner.send(text)
        if result.status in {"rejected", "unavailable"} and self._input_edits == edits:
            self._input.value = text
        self._render(self._owner.snapshot)

    def _input_changed(self, _event=None) -> None:
        self._input_edits += 1

    def ask_about_error(self, error_text: str, diagnostic_id: str) -> None:
        self._history_open = False
        self._stop_observing_history()

        async def run() -> None:
            await self._owner.send(
                t("agent_chat.error_entry", error=error_text), diagnostic_id=diagnostic_id
            )
            self._render(self._owner.snapshot)

        self._render(self._owner.snapshot)
        self._run(run)

    def _run(self, coroutine_factory: Callable[[], object]) -> object | None:
        if self._hooks.run_task is not None:
            return self._hooks.run_task(coroutine_factory)
        try:
            page = self.page
        except RuntimeError:
            return None
        return _run(page, coroutine_factory)

    # Dictation

    def _toggle_voice(self) -> None:
        if self._dictation.active:
            self._stop_dictation(send=True)
        else:
            self._start_dictation()

    def _start_dictation(self) -> None:
        source = self._hooks.dictation
        if source is None or self._dictation.active:
            return
        state = _Dictation()
        state.active = True
        state.base = (self._input.value or "").strip()
        self._dictation = state

        def heard(utterance_id: str, text: str, final: bool) -> None:
            if not state.active:
                return
            if utterance_id not in state.texts:
                state.order.append(utterance_id)
            state.texts[utterance_id] = text.strip()
            if final:
                state.final.add(utterance_id)
                self._show_dictation()

        state.unsubscribe = source.observe(heard)
        state.restore = source.ensure_capture()

        async def limit() -> None:
            await asyncio.sleep(DICTATION_LIMIT_S)
            if self._dictation is state and state.active:
                self._stop_dictation(send=False)

        state.timer = self._run(limit)
        self._voice_tile.set_label("STOP")
        self._voice_tile.set_icon(ft.Icons.STOP)
        self._voice_tile.set_state(True)
        self._input.border_color = COLOR_PRIMARY
        self._input.focused_border_color = COLOR_PRIMARY
        self._show_dictation()

    def _show_dictation(self) -> None:
        self._input.value = self._dictation.text()
        self._input_edits += 1
        update_control_if_mounted(self._input)

    def _stop_dictation(self, *, send: bool) -> None:
        state = self._dictation
        if not state.active:
            return
        state.active = False
        final_text = state.text()
        if state.unsubscribe is not None:
            state.unsubscribe()
        if state.restore is not None:
            state.restore()
        timer = state.timer
        if timer is not None and timer is not asyncio.current_task() and not timer.done():
            timer.cancel()
        self._input.value = final_text
        self._input_edits += 1
        self._voice_tile.set_label("VOICE")
        self._voice_tile.set_icon(ft.Icons.MIC)
        self._voice_tile.set_state(False)
        self._input.border_color = COLOR_DIVIDER
        self._input.focused_border_color = COLOR_PRIMARY
        update_control_if_mounted(self)
        if send and final_text.strip():
            self._run(self._submit)


def _run(page: object | None, coroutine_factory: Callable[[], object]) -> object | None:
    runner = getattr(page, "run_task", None)
    return runner(coroutine_factory) if callable(runner) else None


def _texts(control: ft.Control) -> list[ft.Text]:
    if isinstance(control, ft.Text):
        return [control]
    found: list[ft.Text] = []
    for child in _children(control):
        found.extend(_texts(child))
    return found


def _icons(control: ft.Control) -> list[ft.Icon]:
    if isinstance(control, ft.Icon):
        return [control]
    found: list[ft.Icon] = []
    for child in _children(control):
        found.extend(_icons(child))
    return found


def _children(control: ft.Control) -> list[ft.Control]:
    children: list[ft.Control] = []
    content = getattr(control, "content", None)
    if isinstance(content, ft.Control):
        children.append(content)
    controls = getattr(control, "controls", None)
    if isinstance(controls, list):
        children.extend(item for item in controls if isinstance(item, ft.Control))
    return children
