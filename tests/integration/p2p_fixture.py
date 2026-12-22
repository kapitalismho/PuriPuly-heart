from __future__ import annotations

import asyncio
import contextlib
import json
import re
import time
from collections import defaultdict
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from uuid import UUID

import numpy as np
from pythonosc.osc_message import OscMessage

from puripuly_heart.app.wiring import wiring_capture_runtime as capture
from puripuly_heart.app.wiring import wiring_local_asr_provider_runtime as asr
from puripuly_heart.app.wiring.wiring_runtime_pipeline import (
    compose_runtime_pipeline,
    runtime_pipeline_inputs_from_vnext,
)
from puripuly_heart.app.wiring.wiring_stt_factory import (
    build_peer_capture_session_config_from_vnext,
)
from puripuly_heart.config.overlay_calibration import OverlayCalibration
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext, CaptureTargetIntent
from puripuly_heart.core.audio.desktop_pipeline import DesktopPeerPipeline
from puripuly_heart.core.audio.format import AudioCaptureSpan, AudioFrameF32
from puripuly_heart.core.clock import SystemClock
from puripuly_heart.core.http_extensions import HttpExtensionRegistry
from puripuly_heart.core.overlay.presenter import OverlayPresenter
from puripuly_heart.core.self_capture import SelfCaptureAdmission, SelfCaptureAdmissionStatus
from puripuly_heart.core.storage.secrets import InMemorySecretStore
from puripuly_heart.core.vad.gating import VadGating, create_peer_vad_gating
from puripuly_heart.providers.stt.gemini_transcribe import GeminiTranscribeSTTBackend
from tests.core.test_vrchat_scene_service import (
    CountingSnapshots,
    PinnedWatcherFactory,
    _line,
    _log_name,
    _pinned_service,
    _snapshot,
)
from tests.providers.test_gemini_transcribe_reuse import _Live, _LiveContext, _message


async def until(condition, label, timeout=5):
    try:
        async with asyncio.timeout(timeout):
            while not condition():
                await asyncio.sleep(0.01)
    except TimeoutError as error:
        raise AssertionError(f"timed out: {label}") from error


class Microphone:
    def __init__(self):
        self.speaking = False
        self.speech_frames = 0
        self.frame_starts: dict[int, float] | None = None
        self.closed = False

    async def frames(self):
        silent = np.zeros(512, dtype=np.float32)
        speech = np.full(512, 0.2, dtype=np.float32)
        index = 0
        while not self.closed:
            await asyncio.sleep(0.032)
            now = time.monotonic()
            span = AudioCaptureSpan(
                capture_epoch=1,
                callback_sequence=index,
                source_sample_rate_hz=16000,
                source_start_sample=index * 512,
                source_end_sample=(index + 1) * 512,
                source_start_monotonic_s=now - 0.032,
                source_end_monotonic_s=now,
            )
            if self.speaking:
                self.speech_frames += 1
            samples = speech if self.speaking else silent
            if self.frame_starts is not None:
                tag = len(self.frame_starts) + 1
                assert tag < 4096
                self.frame_starts[tag] = span.source_start_monotonic_s
                value = (8192 if self.speaking else 0) + tag
                samples = np.full(512, value / 32767, dtype=np.float32)
            yield AudioFrameF32(samples, 16000, capture=span)
            index += 1

    async def close(self):
        self.closed = True


def submitted_callbacks(live):
    """Decode source callback tags from all submitted PCM, including quiet preroll."""
    tags = set()
    for item in live.sent:
        if "audio" in item:
            samples = np.frombuffer(item["audio"]["data"], dtype="<i2")
            tags.update((np.unique(samples) & 8191).tolist())
    return tags


class Energy:
    def speech_probability(self, samples, *, sample_rate_hz):
        return float(np.max(samples) > 0.1)

    def reset(self):
        pass


class Sdk:
    def __init__(self, monkeypatch):
        self.streams = defaultdict(list)
        self.max_open = defaultdict(int)
        create = asr.create_stt_backend_from_resolved_config

        def bind_sdk(config, **kwargs):
            backend = create(config, **kwargs)
            assert isinstance(backend, GeminiTranscribeSTTBackend)

            def connect(*, model, config):
                live = _Live()
                key = backend.api_key, channel
                streams = self.streams[key]
                streams.append(live)
                self.max_open[key] = max(self.max_open[key], sum(not s.closed for s in streams))
                return _LiveContext(live)

            channel = config.channel
            backend.live_connect_factory = connect
            return backend

        monkeypatch.setattr(asr, "create_stt_backend_from_resolved_config", bind_sdk)


class Chatbox(asyncio.DatagramProtocol):
    def __init__(self):
        self.messages = []

    def datagram_received(self, data, addr):
        message = OscMessage(data)
        if message.address == "/chatbox/input":
            self.messages.append(message.params[0])


@dataclass
class LocalMT:
    prefix: str
    requests: list[str] = field(default_factory=list)
    gates: dict[str, asyncio.Event] = field(default_factory=dict)
    errors: list[Exception] = field(default_factory=list)

    async def handle(self, reader, writer):
        try:
            headers = (await reader.readuntil(b"\r\n\r\n")).decode("ascii")
            assert headers.startswith("POST /v1/chat/completions HTTP/")
            length = int(re.search(r"(?im)^content-length: (\d+)", headers)[1])
            body = json.loads(await reader.readexactly(length))
            raw = body["messages"][-1]["content"]
            text = raw.rsplit("<input>\n", 1)[1].removesuffix("\n</input>")
            self.requests.append(text)
            if gate := self.gates.get(text):
                await gate.wait()
            response = json.dumps(
                {"choices": [{"message": {"content": f"{self.prefix}: {text}"}}]}
            ).encode()
            writer.write(
                f"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {len(response)}\r\nConnection: close\r\n\r\n".encode()
                + response
            )
            await writer.drain()
        except Exception as error:
            self.errors.append(error)
        finally:
            writer.close()
            await writer.wait_closed()


class Admission:
    async def admit(self, config):
        return SelfCaptureAdmission(SelfCaptureAdmissionStatus.ADMITTED)


class Unmanaged:
    service = None

    async def rebuild(self, **kwargs):
        pass


async def consume_ui(queue):
    while True:
        await queue.get()


def emit(live, text):
    live.push(_message(final=text, include_final=True))


@dataclass
class Participant:
    name: str
    pipeline: object
    scene_log: Path
    scene: object
    mic: Microphone
    mix: Microphone
    chat: Chatbox
    mt: LocalMT
    presenter: OverlayPresenter
    sdk: Sdk

    def room(self, number, members=("A", "B"), access="private"):
        players = {name: f"usr_{UUID(int=ord(name))}" for name in members}
        mode = "private" if access == "invite+" else access
        qualifier = "~canRequestInvite" if access == "invite+" else ""
        instance = f'wrld_{UUID(int=12)}:{number}~{mode}({players["A"]}){qualifier}~region(us)'
        lines = ["Entering Room: Fixture", f"Joining {instance}"]
        lines.extend(f"OnPlayerJoined {name} ({user})" for name, user in players.items())
        lines.extend(
            f'Initialized PlayerAPI "{name}" is {"local" if name == self.name else "remote"}'
            for name in members
        )
        self.append(*lines)

    def append(self, *rows):
        with self.scene_log.open("a", encoding="utf-8") as stream:
            for row in rows:
                print(_line(row), file=stream)

    @property
    def sharing(self):
        return self.pipeline.peer_sharing

    async def start_piece(self, *, channel="self", previous=None):
        source = self.mic if channel == "self" else self.mix
        lives = self.sdk.streams[self.name, channel]
        initial = lives[-1] if lives else None
        index = len(initial.sent) if initial is not None else 0

        def has_piece():
            if not lives or lives[-1] is previous:
                return False
            fresh = lives[-1].sent[index if lives[-1] is initial else 0 :]
            return (
                sum(
                    "audio" in item
                    and np.max(np.frombuffer(item["audio"]["data"], dtype="<i2")) > 4096
                    for item in fresh
                )
                >= 4
            )

        source.speaking = True
        await until(has_piece, f"{self.name} {channel} post-onset speech at SDK")
        return lives[-1]

    async def seal(self, live):
        count = sum("audio_stream_end" in x for x in live.sent)
        self.mic.speaking = False
        try:
            await until(
                lambda: sum("audio_stream_end" in x for x in live.sent) > count,
                "Gemini submission fence",
            )
        except AssertionError as error:
            state = self.pipeline.self_capture.snapshot
            raise AssertionError(
                (
                    self.name,
                    state.state.value,
                    state.failure_reason,
                    "closed",
                    live.closed,
                    "sessions",
                    len(self.sdk.streams[self.name, "self"]),
                    "writes",
                    len(live.sent),
                )
            ) from error

    def captions(self, text):
        return [
            b
            for b in self.presenter.snapshot().blocks
            if b.channel == "peer" and b.primary_text == f"{self.mt.prefix}: {text}"
        ]


@asynccontextmanager
async def participant(name, root, sdk, monkeypatch, *, vrchat=True):
    root.mkdir()
    mic, mix = Microphone(), Microphone()
    clock = SystemClock()
    mt, chat = LocalMT("Say" if name == "A" else "Read"), Chatbox()
    scene_start = time.time()
    scene_log = root / _log_name(scene_start)
    snapshots = CountingSnapshots()
    if vrchat:
        snapshots.items = (_snapshot(99, scene_start, r"C:\Synthetic\VRChat.exe"),)
    scene = _pinned_service(snapshots, PinnedWatcherFactory(), root)
    scene.log_owner = lambda pid, stream: pid == 99 and Path(stream.name) == scene_log
    async with AsyncExitStack() as owned:
        osc, _ = await asyncio.get_running_loop().create_datagram_endpoint(
            lambda: chat, local_addr=("127.0.0.1", 0)
        )
        owned.callback(osc.close)
        server = await asyncio.start_server(mt.handle, "127.0.0.1", 0)
        await owned.enter_async_context(server)
        intent = AppSettingsVNext().intent
        settings = replace(
            AppSettingsVNext(),
            intent=replace(
                intent,
                stt=replace(intent.stt, provider="gemini_transcribe"),
                peer_stt=replace(intent.peer_stt, provider="gemini_transcribe"),
                desktop_audio=replace(
                    intent.desktop_audio, capture_target=CaptureTargetIntent.default_output_device()
                ),
                translation=replace(intent.translation, model="local_llm", connection="ollama"),
                local_llm=replace(
                    intent.local_llm,
                    base_url=f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1",
                ),
                osc=replace(
                    intent.osc,
                    port=osc.get_extra_info("sockname")[1],
                    activation_notice_enabled=False,
                ),
                telemetry=replace(intent.telemetry, enabled=False),
            ),
        )

        def noop(*args, **kwargs):
            return None

        secrets = InMemorySecretStore()
        secrets.set("gemini_api_key", name)
        secrets.set("local_llm_api_key", name)
        inputs = runtime_pipeline_inputs_from_vnext(settings, peer_translation_enabled=True)
        with monkeypatch.context() as injection:
            injection.setattr(
                capture, "create_self_capture_source_adapter", lambda **kw: lambda config: mic
            )
            injection.setattr(
                capture,
                "create_peer_capture_source_adapter",
                lambda **kw: lambda config, target: DesktopPeerPipeline(mix),
            )
            injection.setattr(
                capture,
                "create_self_capture_vad_adapter",
                lambda _tap: lambda c: VadGating(
                    engine=Energy(),
                    sample_rate_hz=16000,
                    speech_threshold=c.vad_speech_threshold,
                    ring_buffer_ms=c.ring_buffer_ms,
                    hangover_ms=c.vad_hangover_ms,
                ),
            )
            injection.setattr(
                capture,
                "create_peer_capture_vad_adapter",
                lambda _tap: lambda c: create_peer_vad_gating(
                    engine=Energy(),
                    sample_rate_hz=16000,
                    speech_threshold=c.vad_speech_threshold,
                    ring_buffer_ms=c.vad_pre_roll_ms,
                    hangover_ms=c.vad_hangover_ms,
                ),
            )
            captures = capture.CaptureOwnerFactory(
                canonical_provider=lambda: settings,
                self_admission=Admission(),
                admit_peer_local=None,
                clock=clock,
                log_basic=noop,
                log_diagnostic=noop,
                source_wrapper=lambda source: source,
                self_state_sink=noop,
                self_diagnostic_sink=noop,
                peer_state_sink=noop,
                peer_diagnostic_sink=noop,
                local_asr_diagnostic_sink=noop,
            )
            pipeline = await compose_runtime_pipeline(
                inputs=inputs,
                secrets=secrets,
                config_path=root / "settings.json",
                clock=clock,
                runtime_logging=None,
                managed_release=Unmanaged(),
                managed_delegate_ready=noop,
                local_asr_factory=lambda store: asr.LocalASRProviderRuntimeFactory(
                    asr.SharedSTTProviderFactory(store, clock, 1.0, None), None, clock
                ),
                self_capture_factory=captures.compose_self,
                peer_capture_factory=captures.compose_peer,
                vrc_mic_state=None,
                vrc_mic_audio_gate=None,
                receiver_active=False,
                stt_failure_sink=noop,
                vrchat_scene=scene,
                http_extensions=HttpExtensionRegistry(root),
            )
        owned.push_async_callback(scene.close)
        owned.push_async_callback(pipeline.resource_owner.close)
        pipeline.translation_runtime_configuration.transform(
            lambda c: replace(c, translation_enabled=True, peer_translation_enabled=True)
        )
        drain = asyncio.create_task(consume_ui(pipeline.ui_events))

        async def stop_drain():
            drain.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await drain

        owned.push_async_callback(stop_drain)
        for start in (
            pipeline.start_callbacks.open_self_ingress,
            pipeline.start_callbacks.open_peer_ingress,
            pipeline.start_callbacks.start_translation_turns,
            pipeline.start_callbacks.start_local_asr,
        ):
            await start()
        await pipeline.start_callbacks.start_output(True)
        presenter = OverlayPresenter(OverlayCalibration())
        owned.push_async_callback(presenter.close)
        await pipeline.translation_output_projection.replace_overlay_sink(presenter)
        peer = Participant(name, pipeline, scene_log, scene, mic, mix, chat, mt, presenter, sdk)
        if vrchat:
            peer.room(1)
        await scene.start()
        await pipeline.self_capture.apply_intent(inputs.self_capture_session, enabled=True)
        assert pipeline.self_capture.snapshot.effective_active, pipeline.self_capture.snapshot
        await pipeline.peer_capture.apply_intent(
            build_peer_capture_session_config_from_vnext(settings), enabled=True
        )
        assert pipeline.peer_capture.snapshot.effective_active, pipeline.peer_capture.snapshot
        try:
            yield peer
        finally:
            for gate in mt.gates.values():
                gate.set()
