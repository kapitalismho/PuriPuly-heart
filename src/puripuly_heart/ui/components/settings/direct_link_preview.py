from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import replace

from puripuly_heart.app.ports.peer_sharing import (
    PeerSharingParticipant,
    PeerSharingPresentation,
    PeerSharingSpeech,
)

_OFF = PeerSharingPresentation(True, None, False, "off", "off", False, (), None)
_HARU = PeerSharingParticipant(1, "Haru", "connected", 1)
_MIO = PeerSharingParticipant(2, "Mio", "connected", 2)
_REI = PeerSharingParticipant(3, "Rei", "connected", 3)
_REI_ABSENT = replace(_REI, state="absent", palette_index=None)


def _on(
    *people: PeerSharingParticipant,
    route: str = "direct",
    mode: str = "auto",
    reason: str | None = None,
) -> PeerSharingPresentation:
    return PeerSharingPresentation(True, None, True, mode, route, True, people, reason)


_ALONE = _on(route="waiting")
_WAITING = _on(_HARU, _MIO, _REI_ABSENT, route="connecting")
_TOGETHER = _on(_HARU, _MIO, _REI)
_GROUP = _on(replace(_HARU, name=None), mode="manual")
_INVITED = _on(route="waiting", mode="manual")
_LISTEN_OFF = _on(_HARU, _MIO, _REI, route="off", reason="listen_off")

_STATES = (
    _ALONE,
    _WAITING,
    _on(_HARU, _MIO, replace(_REI, state="preparing"), route="game_audio", reason="peer_not_ready"),
    _TOGETHER,
    _LISTEN_OFF,
    _on(_HARU, _MIO, route="game_audio", reason="receiver_saturated"),
    _on(_HARU, _MIO, route="off", reason="network_unavailable"),
    _on(route="game_audio", reason="fifth_participant"),
    _on(route="game_audio", reason="room_ineligible"),
    _on(route="game_audio", reason="roster_unknown"),
    _INVITED,
    _on(route="waiting", mode="manual", reason="not_together"),
    _GROUP,
    _on(
        replace(_HARU, name="SakuraMochi0423"),
        replace(_MIO, name="벚꽃모찌떡볶이라면김밥순대튀"),
        replace(_REI, name="WWWWWWWWWWWWWWW"),
    ),
    _OFF,
)

_TALK = (
    (1, ("今日", "今日どこ", "今日どこ行く？"), "오늘 어디 갈래?", 1.0),
    (3, ("カラオケ", "カラオケ行きたい！"), "노래방 가고 싶어!", 0.6),
    (
        2,
        (
            "I know a great place",
            "I know a great place by the lake",
            "I know a great place by the lake where we can sing all night long together",
        ),
        "호숫가에 밤새 같이 노래할 수 있는 좋은 곳을 알아, 이따가 포탈 열어 줄게!",
        5.0,
    ),
)


class DirectLinkPreview:
    notice_accepted = True

    def __init__(self, *, run_task: Callable[..., object], on_finish: Callable[[], None]) -> None:
        self._run_task = run_task
        self._on_finish = on_finish
        self._current = _OFF
        self._run = 0
        self._index = -1
        self._turn = 0
        self._playing = False
        self._observers: set[Callable[[PeerSharingPresentation], None]] = set()
        self._speech_observers: set[Callable[[PeerSharingSpeech], None]] = set()

    def play(self) -> None:
        if self._playing:
            self.finish()
            return
        self._index = -1
        self._interrupt()
        self._playing = True
        self._run_task(self._play, self._run)

    def cycle(self) -> None:
        self._interrupt()
        self._index += 1
        if self._index == len(_STATES):
            self.finish()
        else:
            self._show(_STATES[self._index])

    def finish(self) -> None:
        self._interrupt()
        self._index = -1
        self._on_finish()

    def _interrupt(self) -> None:
        self._run += 1
        self._playing = False

    def _show(self, presentation: PeerSharingPresentation) -> None:
        self._current = presentation
        for callback in tuple(self._observers):
            callback(presentation)

    async def _play(self, run: int) -> None:
        async def after(seconds: float) -> bool:
            await asyncio.sleep(seconds)
            return run == self._run

        while run == self._run:
            for presentation, seconds in ((_OFF, 1.2), (_WAITING, 2.6), (_TOGETHER, 1.4)):
                self._show(presentation)
                if not await after(seconds):
                    return
            for number, drafts, translation, pause in _TALK:
                self._turn += 1
                turn = str(self._turn)
                for index, draft in enumerate(drafts, 1):
                    self._say(number, turn, "original", draft, index == len(drafts))
                    if not await after(0.45):
                        return
                self._say(number, turn, "translation", translation, True)
                if not await after(pause):
                    return
            self._show(_LISTEN_OFF)
            if not await after(2.6):
                return
            self._show(_TOGETHER)
            if not await after(1.4):
                return

    def _say(self, number: int, turn: str, kind: str, text: str, final: bool) -> None:
        speech = PeerSharingSpeech(number, turn, kind, text, final)
        for callback in tuple(self._speech_observers):
            callback(speech)

    def _respond(self, presentation: PeerSharingPresentation) -> None:
        self._interrupt()
        self._show(presentation)

    def presentation(self) -> PeerSharingPresentation:
        return self._current

    def observe(self, callback: Callable[[PeerSharingPresentation], None]) -> Callable[[], None]:
        self._observers.add(callback)
        return lambda: self._observers.discard(callback)

    def observe_speech(self, callback: Callable[[PeerSharingSpeech], None]) -> Callable[[], None]:
        self._speech_observers.add(callback)
        return lambda: self._speech_observers.discard(callback)

    async def accept_notice(self) -> None:
        pass

    async def start(self) -> None:
        self._respond(_ALONE)

    async def stop(self) -> None:
        self._respond(_OFF)

    async def leave(self) -> None:
        self._respond(_ALONE)

    async def invite(self) -> str:
        self._respond(_INVITED)
        return "Direct Link preview"

    async def join(self, invitation: str) -> bool:
        self._respond(_GROUP)
        return True


__all__ = ["DirectLinkPreview"]
