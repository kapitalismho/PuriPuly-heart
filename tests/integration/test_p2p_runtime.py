from __future__ import annotations

import asyncio
import json
import os
import shutil
import socket
import time
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import replace
from pathlib import Path
from uuid import UUID

import httpx
import pytest

from puripuly_heart.app import p2p_transport
from tests.integration.p2p_desktop import desktop_caption_destination
from tests.integration.p2p_fixture import Sdk, emit, participant, submitted_callbacks, until
from tests.providers.test_gemini_transcribe_reuse import _go_away, _interim

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    profile = tmp_path / "profile"
    for name, suffix in {
        "USERPROFILE": "",
        "APPDATA": "AppData/Roaming",
        "LOCALAPPDATA": "AppData/Local",
        "FLET_APP_STORAGE_DATA": "data",
        "FLET_APP_STORAGE_CACHE": "cache",
        "FLET_APP_STORAGE_TEMP": "temp",
    }.items():
        path = profile / suffix
        path.mkdir(parents=True, exist_ok=True)
        monkeypatch.setenv(name, str(path))
    for name in tuple(os.environ):
        if (
            "API_KEY" in name.upper()
            or name.upper().endswith("_PROXY")
            or name.startswith("PURIPULY_HEART_NATIVE_")
        ):
            monkeypatch.delenv(name)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost,::1")
    monkeypatch.setenv("PYTHONPATH", str(ROOT / "src"))
    assert Path(p2p_transport.__file__).resolve().is_relative_to(ROOT / "src")
    unexpected = []
    send = httpx.AsyncClient.send
    resolve = socket.getaddrinfo

    async def inspect_http(client, request, *args, **kwargs):
        if request.url.host != "127.0.0.1" or request.url.path != "/v1/chat/completions":
            unexpected.append("unexpected Python HTTP request")
            raise AssertionError(unexpected[-1])
        return await send(client, request, *args, **kwargs)

    def inspect_dns(host, *args, **kwargs):
        if host not in (None, "", "127.0.0.1", b"127.0.0.1", "localhost", "::1"):
            unexpected.append("unexpected Python name lookup")
            raise AssertionError(unexpected[-1])
        return resolve(host, *args, **kwargs)

    monkeypatch.setattr(httpx.AsyncClient, "send", inspect_http)
    monkeypatch.setattr(socket, "getaddrinfo", inspect_dns)
    yield Sdk(monkeypatch)
    assert not unexpected


@asynccontextmanager
async def private_dht(tmp_path, monkeypatch):
    stage = Path(os.environ.get("PURI_TEST_P2P_STAGE", ROOT / "build/p2p")).resolve()
    node = stage / "node.exe"
    if not node.is_file() or not (stage / "node_modules/hyperdht/testnet.js").is_file():
        if "PURI_TEST_P2P_STAGE" in os.environ:
            pytest.fail("configured private-DHT stage lacks the pinned Node executable or modules")
        pytest.skip("requires staged build/p2p Node and pinned transport dependencies")
    wrapper = Path(__file__).with_name("private_p2p.cjs")
    audit = tmp_path / "request-audit"
    candidate = tmp_path / "helper.cjs"
    shutil.copyfile(ROOT / "native/p2p/helper.cjs", candidate)
    modules = tmp_path / "node_modules"
    if os.name == "nt":
        import _winapi

        _winapi.CreateJunction(str(stage / "node_modules"), str(modules))
    else:
        modules.symlink_to(stage / "node_modules", target_is_directory=True)
    args = [str(stage), str(candidate), str(audit)]
    bootstrap = await asyncio.create_subprocess_exec(
        str(node),
        str(wrapper),
        "bootstrap",
        *args,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        env={k: v for k, v in os.environ.items() if k.upper() in ("SYSTEMROOT", "WINDIR")},
    )
    try:
        port = int(await asyncio.wait_for(bootstrap.stdout.readline(), 5))
        monkeypatch.setattr(
            p2p_transport,
            "_bundled_command",
            lambda: (str(node), str(wrapper), "helper", *args, str(port)),
        )
        yield tmp_path / "request-audit.pids"
    finally:
        bootstrap.stdin.close()
        try:
            assert await asyncio.wait_for(bootstrap.wait(), 3) == 0
        except TimeoutError:
            bootstrap.kill()
            await bootstrap.wait()
            raise
        if os.name == "nt":
            modules.rmdir()
        else:
            modules.unlink()
        assert not audit.exists(), "helper attempted an HTTP request"


async def test_off_keeps_self_chat_and_mixed_peer_selected_mt(tmp_path, monkeypatch, isolated):
    async with participant("A", tmp_path / "A", isolated, monkeypatch) as a:
        own = await a.start_piece()
        emit(own, "Ordinary self.")
        await a.seal(own)
        await until(
            lambda: any("Ordinary self." in msg for msg in a.chat.messages), "ordinary Self OSC"
        )
        mixed = await a.start_piece(channel="peer")
        emit(mixed, "Ordinary mix.")
        a.mix.speaking = False
        await until(lambda: a.captions("Ordinary mix."), "ordinary Peer caption")
        assert a.mt.requests == ["Ordinary self.", "Ordinary mix."]
        assert [entry.text for entry in a.pipeline.peer_runtime.translation_history] == [
            "Ordinary mix."
        ]
        assert not any("Ordinary mix." in msg for msg in a.chat.messages)


async def test_private_dht_slow_translation_and_one_way_listen(tmp_path, monkeypatch, isolated):
    sent = []
    send = p2p_transport.P2PTransport.send

    def observe(transport, link, frame, **kwargs):
        payload = json.loads(frame)
        if payload["type"] == "original":
            sent.append(payload["text"])
        return send(transport, link, frame, **kwargs)

    monkeypatch.setattr(p2p_transport.P2PTransport, "send", observe)
    async with AsyncExitStack() as owned:
        await owned.enter_async_context(private_dht(tmp_path, monkeypatch))
        a, b = [
            await owned.enter_async_context(participant(n, tmp_path / n, isolated, monkeypatch))
            for n in ("A", "B")
        ]
        channel = b.sharing._channel
        channel.cloud_captions = replace(channel.cloud_captions, max_requests=1)
        await asyncio.gather(a.sharing.start_auto(), b.sharing.start_auto())
        await until(lambda: a.scene.room_state()[0] and b.scene.room_state()[0], "both rooms")
        await asyncio.sleep(1.7)
        first, other = await asyncio.gather(a.start_piece(), b.start_piece())
        await until(lambda: a.sharing.direct and b.sharing.direct, "both directions", 12)
        held, queued = "First sentence.", "Next sentence."
        gate = b.mt.gates[held] = asyncio.Event()
        emit(first, held)
        await until(lambda: held in b.mt.requests, "held translation")
        emit(first, queued)
        await until(
            lambda: any(e.text == queued for e in b.pipeline.peer_runtime.translation_history),
            "second original received while the only translation slot is busy",
        )
        assert b.sharing.direct and queued not in b.mt.requests
        gate.set()
        await until(lambda: b.captions(queued), "second translated caption")
        assert b.mt.requests == [held, queued]
        await a.seal(first)
        listen = b.pipeline.peer_capture
        await listen.apply_intent(listen.running_config, enabled=False)
        await until(
            lambda: not a.sharing._session.can_publish and a.sharing.direct,
            "withdrawal acknowledged at sender",
        )
        assert not b.sharing.direct
        private, reverse = "Local only.", "Reverse direction."
        local = await a.start_piece()
        emit(local, private)
        emit(other, reverse)
        await until(lambda: a.captions(reverse), "Listen off does not mute outgoing Self")
        await a.seal(local)
        await until(lambda: any(private in msg for msg in a.chat.messages), "ordinary Self chat")
        assert sent == [held, queued, reverse]
        assert private not in b.mt.requests


async def test_private_dht_cutover_late_chat_and_clean_successor(tmp_path, monkeypatch, isolated):
    wires = []
    send = p2p_transport.P2PTransport.send

    def observe(transport, link, frame, **kwargs):
        payload = json.loads(frame)
        if "text" in payload:
            wires.append((transport, link, frame, payload))
        return send(transport, link, frame, **kwargs)

    monkeypatch.setattr(p2p_transport.P2PTransport, "send", observe)
    async with AsyncExitStack() as owned:
        pids = await owned.enter_async_context(private_dht(tmp_path, monkeypatch))
        import psutil

        a, b = [
            await owned.enter_async_context(participant(n, tmp_path / n, isolated, monkeypatch))
            for n in ("A", "B")
        ]
        a.mic.frame_starts = {}
        capture_window = await owned.enter_async_context(
            desktop_caption_destination(b.presenter, tmp_path)
        )
        await a.sharing.start_auto()
        await until(pids.exists, "sender helper launch")
        sender_helper = psutil.Process(int(pids.read_text().splitlines()[0]))
        assert sender_helper.ppid() == os.getpid()
        await b.sharing.start_auto()
        await until(
            lambda: a.scene.room_state()[0] and b.scene.room_state()[0],
            "owned synthetic room observations",
        )
        await asyncio.sleep(1.7)
        first, other = await asyncio.gather(a.start_piece(), b.start_piece())
        await until(
            lambda: a.sharing.direct and b.sharing.direct, "both verified receiver routes", 12
        )
        b.mix.speaking = True
        await until(lambda: b.mix.speech_frames >= 8, "mixed speech captured in direct mode")
        b.mix.speaking = False
        assert not any(
            any(item.get("audio", {}).get("data", b"").strip(b"\0") for item in session.sent)
            for session in isolated.streams["B", "peer"]
        ), "mixed speech reached Peer recognition during direct operation"
        first.push(_interim("not an original"))
        utterance = "Silver lantern."
        presented_at = {}
        began = time.monotonic()

        async def watch_presentation():
            while "translated" not in presented_at:
                for block in b.presenter.snapshot().blocks:
                    if block.channel != "peer":
                        continue
                    if utterance in (block.primary_text, block.secondary_text):
                        presented_at.setdefault("readable", time.monotonic() - began)
                    if block.primary_text == f"Read: {utterance}":
                        presented_at.setdefault("translated", time.monotonic() - began)
                await asyncio.sleep(0.01)

        observer = asyncio.create_task(watch_presentation())
        gate = b.mt.gates[utterance] = asyncio.Event()
        try:
            emit(first, utterance)
            await until(lambda: utterance in b.mt.requests, "remote selected provider admission")
            exact = next(row for row in wires if row[-1]["text"] == utterance)
            assert exact[-1]["estimated"] is True
            assert exact[-1]["gap"] is None and exact[-1]["seal"] is None
            assert send(*exact[:3])
            await a.seal(first)
            await b.seal(other)
            sender_helper.suspend()
            try:
                await until(lambda: not b.sharing.direct, "fallback after transport loss", 3)
                gate.set()
                await until(
                    lambda: b.captions(utterance), "held translation reached caption after loss"
                )
                history = [
                    item
                    for item in b.pipeline.peer_runtime.translation_history
                    if item.text == utterance
                ]
                assert (
                    len(history)
                    == len(b.captions(utterance))
                    == b.mt.requests.count(utterance)
                    == 1
                )
                assert (
                    history[0].translation_for(history[0].target_language) == f"Read: {utterance}"
                )
                assert str(history[0].utterance_id) in b.captions(utterance)[0].id
                await asyncio.wait_for(observer, 1)
                print(
                    "caption observations after SDK emission(s):",
                    {k: round(v, 3) for k, v in presented_at.items()},
                )
                if capture_window:
                    await asyncio.sleep(0.35)
                    capture_window()
            finally:
                if sender_helper.is_running():
                    sender_helper.resume()
        finally:
            observer.cancel()
            gate.set()
        await until(lambda: b.sharing.direct, "same-room reconnection", 22)
        echo = "An echo."
        emit(first, echo)
        emit(first, echo)
        await until(lambda: b.mt.requests.count(echo) >= 2, "two independent finals after one seal")
        assert b.mt.requests.count(echo) == 2
        echoed_ids = [row[-1]["id"] for row in wires if row[-1]["text"] == echo]
        assert len(echoed_ids) == len(set(echoed_ids)) == 2
        for index, cause in enumerate(("room", "membership", "sharing stop"), 2):
            await a.start_piece()
            prior_connections = len(isolated.streams["A", "self"])
            if cause != "membership":
                await a.seal(first)
            late = f"Old {cause}."
            new = f"Fresh {cause}."
            obsolete = "Obsolete room."
            if cause == "room":
                old_mt = b.mt.gates[obsolete] = asyncio.Event()
                emit(first, obsolete)
                await until(lambda: obsolete in b.mt.requests, "old room selected MT in flight")
            scope_stimulus = time.monotonic()
            if cause == "room":
                a.room(index)
                b.room(index)
            elif cause == "membership":
                for side in (a, b):
                    side.append(f"OnPlayerJoined C (usr_{UUID(int=67)})")
            else:
                await a.sharing.stop()
            await until(lambda: not a.sharing.ready and not b.sharing.direct, f"{cause} cutoff")
            observed_cutoff = time.monotonic()
            if cause == "room":
                old_mt.set()
            if cause == "membership":
                scope_stimulus = time.monotonic()
                for side in (a, b):
                    side.append(f"OnPlayerLeft C (usr_{UUID(int=67)})")
                await until(
                    lambda: all(
                        side.scene.room_state()[0] is not None
                        and len(side.scene.room_state()[0].members) == 2
                        for side in (a, b)
                    ),
                    "both rosters restored",
                )
                assert await a.start_piece() is first
                assert not a.sharing.ready and not b.sharing.direct
                await a.seal(first)
            elif cause == "sharing stop":
                scope_stimulus = time.monotonic()
                await a.sharing.start_auto()
            assert not a.sharing.ready and not b.sharing.direct
            fallback = await b.start_piece(channel="peer")
            mixed = f"Mixed {cause}."
            emit(fallback, mixed)
            b.mix.speaking = False
            await until(
                lambda: b.captions(mixed),
                "mixed Peer recognition reaches listener while direct unavailable",
            )
            if cause != "sharing stop":
                other = await b.start_piece(previous=other)
            else:
                other = await b.start_piece()
            await until(
                lambda: b.sharing.ready and a.sharing.direct,
                "ready sender reaches receiver with revoked own Gemini",
                12,
            )
            assert not a.sharing.ready and not b.sharing.direct
            reverse = f"Reverse {cause}."
            emit(other, reverse)
            await until(
                lambda: a.captions(reverse),
                "one-way direct delivery while other receiver stays on Peer",
            )
            assert len(isolated.streams["A", "self"]) == prior_connections
            old = first
            speech_onset = time.monotonic()
            async with asyncio.TaskGroup() as rearming:
                next_piece = rearming.create_task(a.start_piece(previous=old))
                await until(lambda: a.sharing.ready, "fresh sender authorized")
                ready_at = time.monotonic()
            first = next_piece.result()
            sender_ready = ready_at - observed_cutoff
            await until(lambda: b.sharing.direct, "listener accepts successor", 15)
            direct_ready = time.monotonic() - observed_cutoff
            assert not old.closed, "fresh audio and direct route must not require old provider end"
            assert len(isolated.streams["A", "self"]) == prior_connections + 1
            emit(first, new)
            await a.seal(first)
            await b.seal(other)
            await until(lambda: b.captions(new), "successor reached destination", 5)
            await until(
                lambda: any(new in msg for msg in a.chat.messages), "fresh Self chat at OSC"
            )
            assert not old.closed
            emit(old, late)
            await until(
                lambda: any(late in msg for msg in a.chat.messages), "delayed old Self chat at OSC"
            )
            previous_pcm, fresh_pcm = submitted_callbacks(old), submitted_callbacks(first)
            assert previous_pcm and fresh_pcm
            assert max(previous_pcm) < min(fresh_pcm), "audio (including preroll) recognized twice"
            assert (
                a.mic.frame_starts[min(fresh_pcm)] >= scope_stimulus
            ), "fresh session received old-room PCM"
            assert len([row for row in wires if row[-1]["text"] == new]) == 1
            assert isolated.max_open["A", "self"] == 2
            assert b.mt.requests.count(new) == 1
            assert not any(late == row[-1]["text"] for row in wires)
            assert late not in b.mt.requests
            assert [e.text for e in b.pipeline.peer_runtime.translation_history].count(new) == 1
            if cause == "room":
                assert not b.captions(obsolete)
                assert obsolete not in [
                    entry.text for entry in b.pipeline.peer_runtime.translation_history
                ]
            print(
                f"{cause}: cutoff to observed sender-ready {sender_ready:.2f}s, listener-direct "
                f"{direct_ready:.2f}s; speech stimulus to observed sender-ready "
                f"{ready_at - speech_onset:.2f}s; last old / first fresh PCM callback "
                f"{max(previous_pcm)} / {min(fresh_pcm)}"
            )
        assert "not an original" not in b.mt.requests
        assert "not an original" not in a.mt.requests
        assert not a.mt.errors and not b.mt.errors
    assert all(not psutil.pid_exists(int(pid)) for pid in pids.read_text().splitlines())


async def test_manual_invitation_independent_confirmation(tmp_path, monkeypatch, isolated):
    async with AsyncExitStack() as owned:
        await owned.enter_async_context(private_dht(tmp_path, monkeypatch))
        peers = [
            await owned.enter_async_context(
                participant(n, tmp_path / n, isolated, monkeypatch, vrchat=False)
            )
            for n in ("A", "B")
        ]
        a, b = peers
        invitation = await a.sharing.create_manual()
        await b.sharing.join_manual(invitation)

        def registration_complete():
            return all(
                p.sharing.manual_snapshot and len(p.sharing.manual_snapshot.members) == 2
                for p in peers
            )

        await until(registration_complete, "manual DHT discovery and registration", 12)
        reviews = [p.sharing.manual_snapshot for p in peers]
        assert not any(p.sharing.direct for p in peers)
        for p, review in zip(peers, reviews, strict=True):
            p.sharing.confirm_manual(review)
        await asyncio.sleep(1.7)
        live, other = await asyncio.gather(a.start_piece(), b.start_piece())
        await until(
            lambda: a.sharing.direct and b.sharing.direct, "confirmed manual group receives", 12
        )
        text = "Manual group."
        emit(live, text)
        await until(lambda: b.captions(text), "confirmed group translated at receiver")
        await asyncio.gather(*(p.sharing.stop() for p in peers))
        await asyncio.gather(*(p.sharing.join_manual(invitation) for p in peers))
        for p, old in zip(peers, reviews, strict=True):
            p.sharing.confirm_manual(old)
            assert p.sharing.manual_snapshot is None
            assert not p.sharing.direct
        replacement = await a.sharing.create_manual()
        await b.sharing.join_manual(replacement)
        await until(registration_complete, "replacement manual group registration", 12)
        for p, old in zip(peers, reviews, strict=True):
            p.sharing.confirm_manual(old)
            assert p.sharing.manual_snapshot != old
            assert not p.sharing.direct
        emit(live, "Before reconfirmation.")
        await a.seal(live)
        await until(
            lambda: any("Before reconfirmation." in msg for msg in a.chat.messages),
            "unconfirmed speech stays at Self",
        )
        assert b.mt.requests == [text]
        for p in peers:
            p.sharing.confirm_manual(p.sharing.manual_snapshot)
        await b.seal(other)
        await asyncio.sleep(1.7)
        for stream in (live, other):
            stream.push(_go_away(time_left="0s"))
        await until(lambda: live.closed and other.closed, "retired manual-group streams closed")
        fresh, _ = await asyncio.gather(a.start_piece(previous=live), b.start_piece(previous=other))
        await until(
            lambda: all(p.sharing.direct for p in peers), "fresh invite confirmed after stop", 12
        )
        emit(fresh, "Replacement group.")
        await until(
            lambda: b.captions("Replacement group."), "new group accepts fresh independent Self"
        )


@pytest.mark.parametrize(
    ("names", "access"), [("AB", "invite+"), ("ABC", "friends"), ("ABCD", "hidden")]
)
async def test_all_members_receive_independent_originals(
    names, access, tmp_path, monkeypatch, isolated
):
    async with AsyncExitStack() as owned:
        await owned.enter_async_context(private_dht(tmp_path, monkeypatch))
        peers = [
            await owned.enter_async_context(participant(n, tmp_path / n, isolated, monkeypatch))
            for n in names
        ]
        for p in peers:
            p.room(2, names, access)
        await asyncio.gather(*(p.sharing.start_auto() for p in peers))

        def complete():
            return all(
                (room := p.scene.room_state()[0]) and len(room.members) == len(names) for p in peers
            )

        await until(complete, "every member has the current roster")
        await asyncio.sleep(1.7)
        streams = await asyncio.gather(*(p.start_piece() for p in peers))
        await until(
            lambda: all(p.sharing.direct for p in peers), "all roster pairs authenticated", 12
        )
        same = "Two voices."
        received_ids = [set() for _ in peers]
        received_styles = [set() for _ in peers]
        for i, live in enumerate(streams):
            text = same if i < 2 else f"Voice {names[i]}."
            emit(live, text)
            for j, listener in enumerate(peers):
                if i != j:

                    def unseen():
                        return next(
                            (b for b in listener.captions(text) if b.id not in received_ids[j]),
                            None,
                        )

                    await until(unseen, "distinct listener caption for current sender")
                    block = unseen()
                    received_ids[j].add(block.id)
                    received_styles[j].add(block.speaker_style)
        for i, p in enumerate(peers):
            expected = sorted(
                same if j < 2 else f"Voice {name}." for j, name in enumerate(names) if j != i
            )
            history = p.pipeline.peer_runtime.translation_history
            await until(lambda: len(history) >= len(expected), "distinct remote caption contexts")
            assert sorted(entry.text for entry in history) == expected
            assert len({entry.utterance_id for entry in history}) == len(expected)
            assert len(received_styles[i]) == len(expected)


@pytest.mark.parametrize(
    "transition",
    [
        "stop",
        "restart",
        "queued_create",
        "queued_invalid_join",
        "invalid_join",
        "observed_move",
        "new_manual_group",
    ],
)
async def test_held_original_follows_observed_room_not_start_request(
    transition, tmp_path, monkeypatch, isolated
):
    from puripuly_heart.core.peer_sharing.session import ManualGroup

    text = "Held at the listener."
    displayed = set()

    class Display:
        async def replace_snapshot(self, snapshot, **kwargs):
            displayed.update(
                block.id
                for block in snapshot.blocks
                if block.channel == "peer" and block.primary_text == f"Read: {text}"
            )

    async with AsyncExitStack() as owned:
        await owned.enter_async_context(private_dht(tmp_path, monkeypatch))
        a, b = [
            await owned.enter_async_context(participant(n, tmp_path / n, isolated, monkeypatch))
            for n in ("A", "B")
        ]
        b.presenter.attach_bridge(Display())
        owned.callback(b.presenter.detach_bridge)
        await asyncio.gather(a.sharing.start_auto(), b.sharing.start_auto())
        await until(lambda: a.scene.room_state()[0] and b.scene.room_state()[0], "initial room")
        await asyncio.sleep(1.7)
        sender, listener = await asyncio.gather(a.start_piece(), b.start_piece())
        await until(lambda: a.sharing.direct and b.sharing.direct, "both verified routes", 12)
        gate = b.mt.gates[text] = asyncio.Event()
        emit(sender, text)
        await until(lambda: text in b.mt.requests, "authentic original at listener MT")

        async with asyncio.TaskGroup() as tasks:
            try:
                if transition == "new_manual_group":
                    await b.sharing.create_manual()
                    assert b.sharing.manual_snapshot is not None
                elif transition == "invalid_join":
                    await b.sharing.join_manual(ManualGroup(b"", "", 0))
                    assert b.sharing.manual_snapshot is None
                stop = tasks.create_task(b.sharing.stop())
                await until(
                    lambda: not b.sharing.direct and not b.sharing.ready, "stop revoked sharing"
                )
                if transition in {"restart", "observed_move"}:
                    tasks.create_task(b.sharing.start_auto())
                elif transition == "queued_create":
                    tasks.create_task(b.sharing.create_manual())
                elif transition == "queued_invalid_join":
                    tasks.create_task(b.sharing.join_manual(ManualGroup(b"", "", 0)))
                if transition == "observed_move":
                    b.room(2)

                if transition in {"observed_move", "new_manual_group"}:
                    # Only the room cutoff can finish the stop before the MT response.
                    await asyncio.wait_for(asyncio.shield(stop), 5)
                else:
                    late = "Local only during stop."
                    emit(listener, late)
                    await b.seal(listener)
                    await until(
                        lambda: any(late in msg for msg in b.chat.messages), "ordinary Self chat"
                    )
                    assert late not in a.mt.requests
                    assert not stop.done(), "same-room delivery must still be draining"
            finally:
                gate.set()
        assert b.mt.requests.count(text) == 1
        assert len(displayed) == (0 if transition in {"observed_move", "new_manual_group"} else 1)
        if transition == "queued_create":
            assert b.sharing.manual_snapshot is not None
