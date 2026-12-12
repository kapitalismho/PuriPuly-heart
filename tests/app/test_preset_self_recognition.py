from __future__ import annotations

import asyncio
import io
import wave
from contextlib import aclosing
from dataclasses import replace
from functools import partial

import httpx
import numpy as np
import pytest

from puripuly_heart.app.wiring import wiring_capture_runtime
from puripuly_heart.app.wiring.wiring_stt_factory import build_self_capture_session_config
from puripuly_heart.config.settings_vnext.facade import load_vnext_settings
from puripuly_heart.config.settings_vnext.preset_projection import snapshot_preset
from puripuly_heart.config.settings_vnext.preset_schema import PresetSlot
from puripuly_heart.config.settings_vnext.serialization import to_json_text
from puripuly_heart.core.audio.format import AudioFrameF32
from puripuly_heart.core.vad import bundled, silero
from puripuly_heart.providers.stt import custom
from tests.app import test_index_translation_composed as harness

composed = harness.composed
operation = harness.operation


class SyntheticSource:
    def __init__(self):
        self.input = asyncio.Queue()
        self.closed = False

    async def frames(self):
        while True:
            yield await self.input.get()

    async def close(self):
        self.closed = True


class SyntheticVadInference:
    def __init__(self, *, model_path):
        pass

    def speech_probability(self, samples, *, sample_rate_hz):
        return 0.65 if samples[0] else 0.0

    def reset(self):
        pass


@pytest.mark.asyncio
@pytest.mark.parametrize("changed_scope", [True, False], ids=["vad-only", "same-scope"])
async def test_preset_while_talk_off_delivers_final_after_enabling(
    composed, monkeypatch, changed_scope
):
    path, _, create = composed
    seed = load_vnext_settings(path).settings
    endpoint = "http://127.0.0.1:9/v1/audio/transcriptions"
    speech_stt = replace(
        seed.intent.stt,
        provider="custom_offline",
        custom=replace(seed.intent.stt.custom, endpoint=endpoint),
        vad_speech_threshold=0.5,
    )
    preset = replace(seed, intent=replace(seed.intent, stt=speech_stt))
    target = "ja" if preset.intent.languages.target_language != "ja" else "en"
    other_target = replace(
        preset,
        intent=replace(
            preset.intent, languages=replace(preset.intent.languages, target_language=target)
        ),
    )
    initial_stt = replace(speech_stt, vad_speech_threshold=0.8) if changed_scope else speech_stt
    seeded = replace(
        seed,
        intent=replace(
            seed.intent,
            stt=initial_stt,
            presets=seed.intent.presets.update(
                PresetSlot(1, configuration=snapshot_preset(preset))
            ).update(PresetSlot(2, configuration=snapshot_preset(other_target))),
        ),
    )
    initial_config = build_self_capture_session_config(seeded)
    preset_config = build_self_capture_session_config(preset)
    assert initial_config.provider_signature == preset_config.provider_signature
    assert (initial_config.runtime_signature != preset_config.runtime_signature) is changed_scope
    path.write_text(to_json_text(seeded), encoding="utf-8")
    monkeypatch.setenv("SONIOX_API_KEY", "synthetic-peer-readiness-only")

    sources = []

    def open_source(_config):
        source = SyntheticSource()
        sources.append(source)
        return source

    monkeypatch.setattr(
        wiring_capture_runtime, "create_self_capture_source_adapter", lambda **_: open_source
    )
    monkeypatch.setattr(
        bundled, "bundled_silero_vad_onnx_path", lambda: path.parent / "unused.onnx"
    )
    monkeypatch.setattr(silero, "SileroVadOnnx", SyntheticVadInference)

    requests = []
    clients = []
    expected_text = "synthetic Self recognition final"

    def respond(request):
        requests.append(request)
        return httpx.Response(200, json={"text": expected_text})

    def http_client(**kwargs):
        client = httpx.AsyncClient(transport=httpx.MockTransport(respond), **kwargs)
        clients.append(client)
        return client

    monkeypatch.setattr(
        custom,
        "CustomSTTBackend",
        partial(custom.CustomSTTBackend, http_client_factory=http_client),
    )
    app, _ = create()
    await app.start()
    control = app.control()
    dormant = (await control.query("capture.channels", {}))["channels"]
    assert dormant["self"]["runtime_provider"] == "custom_offline"
    assert dormant["self"]["provider"]["has_resources"]
    assert dormant["self"]["provider"]["provider_live"]
    assert not dormant["self"]["desired_active"] and not dormant["self"]["effective_active"]

    applied = await operation(app, "presets.apply", {"selector": 1}, "preset-during-talk-off")
    assert applied["status"] == ("applied" if changed_scope else "noop")
    assert applied["saved"] and applied["runtime_converged"]
    assert app.compatibility_settings().intent.stt.vad_speech_threshold == 0.5
    assert (await control.query("capture.channels", {}))["channels"] == dormant
    assert not sources and not clients and not requests

    opened = await operation(
        app, "capture.set", {"channel": "self", "enabled": True}, "enable-talk"
    )
    assert opened["status"] == "applied"
    active = opened["channel"]
    assert active["desired_active"] and active["effective_active"]
    (source,) = sources
    samples = np.zeros(48 * 512, dtype=np.float32)
    samples[: 8 * 512] = 0.25
    stream = control.events.subscribe(
        topics=["transcript"],
        channel="self",
        include_transcripts=True,
        include_translations=False,
        after=control.events.sequence,
    )
    async with aclosing(stream):
        source.input.put_nowait(AudioFrameF32(samples, 16000))
        transcript = await asyncio.wait_for(anext(stream), timeout=3)
    assert transcript["text"] == expected_text
    assert transcript["channel"] == "self" and transcript["utterance_id"]
    (request,) = requests
    assert request.method == "POST" and str(request.url) == endpoint
    with wave.open(io.BytesIO(request.content[request.content.index(b"RIFF") :])) as audio:
        assert (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) == (16000, 1, 2)
        pcm = np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2")
    assert np.count_nonzero(pcm) == 8 * 512
    assert (
        active["provider"]["generation"] != dormant["self"]["provider"]["generation"]
    ) is changed_scope

    reapplied = await operation(app, "presets.apply", {"selector": 1}, "reapply-with-talk-on")
    assert reapplied["status"] == "noop" and reapplied["runtime_converged"]
    unrelated = await operation(app, "presets.apply", {"selector": 2}, "change-translation-target")
    assert unrelated["status"] == "applied" and unrelated["runtime_converged"]
    assert app.compatibility_settings().intent.languages.target_language == target
    assert (await control.query("capture.channels", {}))["channels"] == {
        "self": active,
        "peer": dormant["peer"],
    }
    assert sources == [source] and not source.closed
    (client,) = clients
    stopped = await operation(
        app, "capture.set", {"channel": "self", "enabled": False}, "disable-talk"
    )
    assert stopped["status"] == "applied" and source.closed
    assert client.is_closed
