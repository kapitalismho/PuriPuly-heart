from __future__ import annotations

import json
from collections import deque
from dataclasses import replace

import pytest

from puripuly_heart.app.wiring import wiring_runtime_pipeline
from puripuly_heart.composition import application_runtime
from puripuly_heart.config.settings_vnext.facade import load_vnext_settings
from puripuly_heart.config.settings_vnext.serialization import to_dict
from puripuly_heart.core.osc.udp_sender import VrchatOscUdpSender
from tests.app import test_index_translation_composed as harness
from tests.app.test_stt_provider_apply_vertical import _ScopedProviderFactory

composed = harness.composed
operation = harness.operation
wait_until = harness.wait_until


@pytest.mark.asyncio
async def test_saved_chatbox_format_reaches_self_output_after_apply_and_restart(
    composed, monkeypatch
):
    path, http, create = composed
    seed = load_vnext_settings(path).settings
    seed = replace(
        seed,
        intent=replace(seed.intent, osc=replace(seed.intent.osc, chatbox_include_source=True)),
    )
    path.write_text(json.dumps(to_dict(seed)), encoding="utf-8")
    monkeypatch.setenv("SONIOX_API_KEY", "synthetic-readiness-only")
    asr = _ScopedProviderFactory()
    monkeypatch.setattr(application_runtime, "SharedSTTProviderFactory", lambda **_: asr)
    chatbox: deque[str] = deque(maxlen=5)

    class RecordingSender(VrchatOscUdpSender):
        def send_chatbox(self, text: str) -> None:
            chatbox.append(text)

    monkeypatch.setattr(wiring_runtime_pipeline, "VrchatOscUdpSender", RecordingSender)
    custom = "{previous_original:30} ({previous_translation})\\n[{translation}]\\n{original}"

    async def deliver(app, text: str, request_id: str) -> None:
        delivered = len(chatbox)
        sent = await operation(app, "text.submit", {"text": text}, request_id)
        assert sent["status"] == "applied"
        await wait_until(lambda: len(chatbox) > delivered)

    app, _presentation = create()
    await app.start()
    enabled = await operation(app, "translation.set", {"enabled": True}, "enable")
    assert enabled["status"] == "applied"
    await deliver(app, "sample one", "default-turn")
    applied = await operation(
        app, "settings.apply", {"changes": {"chatbox.source.format": custom}}, "custom-format"
    )
    assert applied["status"] == "applied"
    await deliver(app, "sample two", "custom-turn")
    await deliver(app, "sample three", "follow-up-turn")
    await app.stop()
    assert load_vnext_settings(path).settings.intent.osc.chatbox_source_format == custom

    fresh, _fresh_presentation = create()
    await fresh.start()
    enabled = await operation(fresh, "translation.set", {"enabled": True}, "enable-fresh")
    assert enabled["status"] in {"applied", "noop"}
    await deliver(fresh, "sample four", "restarted-turn")

    assert list(chatbox) == [
        "sample one (Synthetic translation)",
        "[Synthetic translation]\nsample two",
        "sample two (Synthetic translation)\n[Synthetic translation]\nsample three",
        "[Synthetic translation]\nsample four",
    ]
    assert len(http.index_requests) == 4
