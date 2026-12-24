from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from typing import Literal
from uuid import uuid4

from puripuly_heart.core.lifecycle import LifecycleScope, start_lifecycle_task

from . import process
from .authority import InputSession, VoiceInputEvent, VoiceInputIdentity, VoiceInputSink
from .capture import VoiceCommandCapture
from .decision_owner import DecisionOwner

_STARTUP_SECONDS = 5.0
_STOP_GRACE_SECONDS = 1.0


class VoiceInputRuntime:
    def __init__(
        self, *, capture: VoiceInputSink | None = None, decisions: DecisionOwner | None = None
    ) -> None:
        self._capture = capture
        self._decisions = decisions
        self._scope = LifecycleScope("voice-input")
        self._session: InputSession | None = None
        self._latest: InputSession | None = None
        self._child: asyncio.subprocess.Process | None = None
        self._supervisor: asyncio.Task[None] | None = None
        self._applied = asyncio.Event()
        self._applied.set()
        self._closed = False
        self._cleanup_failed = False
        self._hand = "left"
        self._generation = 0

    def _handoff(self, event: VoiceInputEvent) -> None:
        if self._decisions is not None:
            self._decisions.input_event(event)
        if self._capture is not None:
            self._capture(event)

    def _retired(self, session: str) -> None:
        if self._decisions is not None:
            self._decisions.session_ended(session)
        if isinstance(self._capture, VoiceCommandCapture):
            self._capture.session_ended(session)

    async def configure(self, *, enabled: bool, hand: str = "left") -> None:
        if type(enabled) is not bool or hand not in ("left", "right"):
            raise ValueError("invalid voice input configuration")
        if self._closed and enabled:
            raise RuntimeError("voice input closed")
        previous = self._session
        if previous is not None:
            previous.expire_overdue_turn()
        if (
            enabled
            and previous is not None
            and previous.hand == hand
            and not previous.stopped.done()
        ):
            await self._wait_applied()
            return
        if not enabled and previous is None and not self._cleanup_failed:
            self._hand = hand
            await self._wait_applied()
            return
        if previous is not None:
            previous.retire("hand_changed" if enabled else "disabled")
        self._applied.set()
        self._hand = hand
        self._session = (
            InputSession(
                str(uuid4()),
                hand,
                self._handoff if self._capture is not None else None,
                on_retired=self._retired,
            )
            if enabled
            else None
        )
        if self._session is not None:
            self._latest = self._session
        self._applied = self._session.startup if self._session is not None else asyncio.Event()
        self._generation += 1
        if self._supervisor is None or self._supervisor.done():
            self._supervisor = start_lifecycle_task(
                self._scope, self._reconcile(), name=f"supervise-{self._generation}"
            )
        await self._wait_applied()

    async def _wait_applied(self) -> None:
        await self._applied.wait()
        if self._cleanup_failed:
            raise RuntimeError("voice input cleanup incomplete")

    async def _reconcile(self) -> None:
        while True:
            if self._child is not None:
                try:
                    await process.stop_worker(self._child, _STOP_GRACE_SECONDS)
                except OSError, TimeoutError:
                    self._cleanup_failed = True
                    if self._session is not None:
                        self._session.retire("cleanup_failed")
                    self._applied.set()
                    return
                self._child = None
                self._cleanup_failed = False
            session = self._session
            if session is None or session.stopped.done():
                self._applied.set()
                return
            deadline = asyncio.get_running_loop().time() + _STARTUP_SECONDS
            try:
                async with asyncio.timeout_at(deadline):
                    self._child = await process.spawn_worker(session.session, session.hand)
                await process.monitor(self._child, session, deadline)
            except TimeoutError:
                session.retire("startup_timeout")
            except process.MissingActionsError:
                session.retire("actions_missing")
            except FileNotFoundError:
                session.retire("executable_missing")
            except OSError:
                session.retire("spawn_failed")

    def acknowledge_capture(
        self, identity: VoiceInputIdentity, *, microphone_available: bool, buffer_available: bool
    ) -> bool:
        """Report current microphone and command-buffer availability on the event loop."""
        session = self._session
        child = self._child
        if session is not None and session.worker_running and child is not None:
            if child.returncode is not None:
                session.retire("child_exited")
            elif child.stdout is not None and child.stdout.at_eof():
                session.retire("pipe_eof")
        return session is not None and session.acknowledge_capture(
            identity, microphone_available=microphone_available, buffer_available=buffer_available
        )

    def status(self) -> dict[str, object]:
        session = self._session
        if session is not None:
            session.expire_overdue_turn()
        latest = self._latest
        reason = session.reason if session else None
        return {
            "enabled": session is not None,
            "hand": self._hand,
            "generation": self._generation,
            "session": session.session if session else None,
            "seq": session.seq if session else 0,
            "ms": session.ms if session else 0,
            "epoch": session.epoch if session else 0,
            "turn": session.turn if session else 0,
            "state": session.state if session else "disabled",
            "reason": "cleanup_failed" if self._cleanup_failed else reason,
            "worker_running": session.worker_running if session else False,
            "available": session.available if session else False,
            "capture_available": session.capture_available if session else False,
            "ready": session.ready if session else False,
            "last_command": (
                self._capture.last_command
                if isinstance(self._capture, VoiceCommandCapture)
                else None
            ),
            "last_decision": self._decisions.last if self._decisions is not None else None,
            "last_terminal": (
                latest.last_terminal.status() if latest and latest.last_terminal else None
            ),
            "last_loss": latest.last_loss.status() if latest and latest.last_loss else None,
        }

    def pulse(self, cue: Literal["ready", "applied", "check"]) -> None:
        if cue not in ("ready", "applied", "check"):
            raise ValueError("invalid haptic cue")
        self._send({"type": "haptic", "cue": cue})

    def show_text(self, lines: Sequence[str], locale: str) -> None:
        self._send({"type": "notice", "lines": list(lines), "locale": locale})

    def _send(self, command: Mapping[str, object]) -> None:
        session = self._session
        child = self._child
        if (
            session is None
            or child is None
            or session.stopped.done()
            or not session.worker_running
            or child.returncode is not None
        ):
            return
        process.send_command(child, command)

    async def close(self) -> None:
        self._closed = True
        await self.configure(enabled=False, hand=self._hand)
        if isinstance(self._capture, VoiceCommandCapture):
            await self._capture.close()
        await self._scope.close()
