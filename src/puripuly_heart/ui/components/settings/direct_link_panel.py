from __future__ import annotations

from collections.abc import Awaitable, Callable

import flet as ft

from puripuly_heart.app.ports.peer_sharing import (
    PeerSharingActions,
    PeerSharingParticipant,
    PeerSharingPresentation,
    PeerSharingSpeech,
    unavailable_presentation,
)
from puripuly_heart.ui import motion
from puripuly_heart.ui.components.power_button import PowerButton
from puripuly_heart.ui.components.settings.card_kit import SettingsCardKit
from puripuly_heart.ui.components.settings.direct_link_modals import (
    DirectLinkNotice,
    build_invite_dialog,
)
from puripuly_heart.ui.components.settings.direct_link_people import (
    CARD_HEIGHT,
    DirectLinkPeopleCard,
    PeopleView,
    PersonView,
)
from puripuly_heart.ui.i18n import t
from puripuly_heart.ui.theme import COLOR_ERROR, COLOR_SUCCESS, secondary_text_button_style

_TILE_WIDTH = 240
_GAP = 16
_MAX_OTHERS = 3
_WAITING_DELAY_S = 1.5

_ROOM_MESSAGES = {
    "fifth_participant": "direct_link.room.crowded",
    "room_ineligible": "direct_link.room.ineligible",
    "roster_unknown": "direct_link.room.unknown",
}
_REASON_MESSAGES = {
    "listen_off": "direct_link.say.listen_off",
    "listen_unavailable": "direct_link.say.listen_unavailable",
    "receiver_saturated": "direct_link.say.game_audio",
    "receiver_unavailable": "direct_link.say.game_audio",
    "network_unavailable": "direct_link.say.network",
}
_DELAYED_MESSAGES = ("direct_link.waiting", "direct_link.say.not_together")


def people_view(presentation: PeerSharingPresentation) -> PeopleView:
    if not presentation.active:
        return PeopleView(asleep=True)
    manual = presentation.mode == "manual"
    reason = presentation.fallback_reason
    if reason in _ROOM_MESSAGES:
        return PeopleView(big=t(_ROOM_MESSAGES[reason]), can_leave=manual)
    participants = presentation.participants
    absent = [person for person in participants if person.state == "absent"]
    alone = len(absent) == len(participants)
    if reason in _REASON_MESSAGES:
        say = t(_REASON_MESSAGES[reason])
    elif manual and reason == "roster_mismatch":
        say = t("direct_link.say.uninvited")
    elif reason == "not_together":
        say = t("direct_link.say.not_together")
    elif alone and (manual or participants):
        say = t("direct_link.waiting")
    else:
        say = ""
    return PeopleView(
        people=tuple(
            _person_view(
                person, direct=presentation.receive_route == "direct", quiet=alone or bool(say)
            )
            for person in participants
        ),
        can_invite=not participants or (manual and len(participants) < _MAX_OTHERS),
        can_leave=manual,
        say=say,
    )


def _person_view(person: PeerSharingParticipant, *, direct: bool, quiet: bool) -> PersonView:
    note = ""
    if not quiet and person.state != "connected":
        note = t("direct_link.waiting" if person.state == "absent" else "direct_link.preparing")
    return PersonView(
        person.number,
        person.name or t("direct_link.person", number=person.number),
        "none" if person.state == "absent" else "direct" if direct else "linked",
        person.palette_index,
        note,
    )


class DirectLinkPanel:
    def __init__(
        self,
        kit: SettingsCardKit,
        *,
        sharing: Callable[[], PeerSharingActions | None],
        run_task: Callable[..., object],
    ) -> None:
        self._kit = kit
        self._sharing = sharing
        self._run_task = run_task
        self._scope = motion.MotionScope()
        self._unsubscribe: tuple[Callable[[], None], ...] = ()
        self._presentation = unavailable_presentation()
        self._notice: DirectLinkNotice | None = None
        self._invite: ft.AlertDialog | None = None
        self._busy = False
        self._waited = False
        self._tile = PowerButton("LINK", ft.Icons.LINK, self._on_tile)
        self._leave = ft.TextButton(
            content=t("direct_link.leave"),
            style=secondary_text_button_style(size=20),
            on_click=lambda _e: self._start(self._leave_group),
        )
        self._card = DirectLinkPeopleCard(
            leave_button=self._leave, on_invite=self._on_invite, motion_scope=self._scope
        )
        self.rows: tuple[ft.Control, ...] = (
            ft.Row(
                [ft.Container(self._tile, width=_TILE_WIDTH, height=CARD_HEIGHT), self._card],
                spacing=_GAP,
            ),
        )
        self._render(animate=False)

    def on_visible(self) -> None:
        self._unbind()
        actions = self._sharing()
        if actions is not None:
            self._unsubscribe = (
                actions.observe(self._on_presentation),
                actions.observe_speech(self._on_speech),
            )
            self._presentation = actions.presentation()
        self._waited = True
        self._render(animate=False)

    def on_hidden(self) -> None:
        self._unbind()
        self._scope.reset(update=False)
        self._card.reset()
        self._close_dialogs()

    def apply_locale(self) -> None:
        self._leave.content = t("direct_link.leave")
        self._close_dialogs()
        self._render(animate=False)

    def _unbind(self) -> None:
        for unsubscribe in self._unsubscribe:
            unsubscribe()
        self._unsubscribe = ()

    def _on_presentation(self, presentation: PeerSharingPresentation) -> None:
        if presentation.active != self._presentation.active:
            self._waited = False
        self._presentation = presentation
        self._render(animate=True)

    def _on_speech(self, speech: PeerSharingSpeech) -> None:
        self._card.speak(speech.number, speech.kind, speech.turn, speech.text, speech.final)

    def _render(self, *, animate: bool) -> None:
        presentation = self._presentation
        self._tile.disabled = not presentation.available
        self._tile.set_state(presentation.active, is_starting=self._busy)
        view = people_view(presentation)
        waiting = view.say in {t(key) for key in _DELAYED_MESSAGES}
        if waiting and not self._waited:
            if self._scope.later(self._card, _WAITING_DELAY_S, self._show_waiting, key="waiting"):
                view = PeopleView(view.people, view.can_invite, view.can_leave)
        elif not waiting:
            self._scope.cancel("waiting")
        self._card.render(view, animate=animate)

    def _show_waiting(self) -> None:
        self._waited = True
        self._render(animate=True)

    def _start(self, action: Callable[[PeerSharingActions], Awaitable[None]]) -> None:
        actions = self._sharing()
        if actions is None or self._busy:
            return
        self._busy = True
        self._render(animate=True)
        self._run_task(self._perform, action, actions)

    async def _perform(
        self,
        action: Callable[[PeerSharingActions], Awaitable[None]],
        actions: PeerSharingActions,
    ) -> None:
        try:
            await action(actions)
        except Exception:
            self._kit.show_snackbar(t("direct_link.error"), COLOR_ERROR)
        finally:
            self._busy = False
            self._presentation = actions.presentation()
            self._render(animate=True)

    def _on_tile(self) -> None:
        actions = self._sharing()
        if actions is None or self._busy or not self._presentation.available:
            return
        if self._presentation.active:
            self._start(self._turn_off)
        elif actions.notice_accepted:
            self._start(self._turn_on)
        else:
            page = self._kit.page()
            if page is not None:
                self._notice = DirectLinkNotice(
                    page, on_accept=lambda: self._start(self._accept_and_turn_on)
                )
                self._notice.open()

    @staticmethod
    async def _turn_on(actions: PeerSharingActions) -> None:
        await actions.start()

    @staticmethod
    async def _accept_and_turn_on(actions: PeerSharingActions) -> None:
        await actions.accept_notice()
        await actions.start()

    @staticmethod
    async def _turn_off(actions: PeerSharingActions) -> None:
        await actions.stop()

    @staticmethod
    async def _leave_group(actions: PeerSharingActions) -> None:
        await actions.leave()

    def _on_invite(self) -> None:
        if self._presentation.mode == "manual":
            self._start(self._create_invitation)
            return
        page = self._kit.page()
        if page is not None:
            self._invite = build_invite_dialog(
                on_create=lambda: self._choose(self._create_invitation),
                on_paste=lambda: self._choose(self._paste_invitation),
            )
            motion.show_modal(page, self._invite)

    def _choose(self, action: Callable[[PeerSharingActions], Awaitable[None]]) -> None:
        self._close_dialogs()
        self._start(action)

    async def _create_invitation(self, actions: PeerSharingActions) -> None:
        await ft.Clipboard().set(await actions.invite())
        self._kit.show_snackbar(t("direct_link.invite.copied"), COLOR_SUCCESS)

    async def _paste_invitation(self, actions: PeerSharingActions) -> None:
        if not await actions.join(await ft.Clipboard().get() or ""):
            self._kit.show_snackbar(t("direct_link.invite.invalid"), COLOR_ERROR)

    def _close_dialogs(self) -> None:
        page = self._kit.page()
        notice, self._notice = self._notice, None
        invite, self._invite = self._invite, None
        if page is None:
            return
        if notice is not None and notice.dialog.open:
            notice.close()
        if invite is not None and invite.open:
            motion.close_modal(page, invite)


__all__ = ["DirectLinkPanel", "people_view"]
