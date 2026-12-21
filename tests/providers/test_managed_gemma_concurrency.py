from __future__ import annotations

import asyncio
import json
from contextlib import suppress
from dataclasses import dataclass, field
from uuid import uuid4

import pytest

from puripuly_heart.core.local_translation.assets import e4b_gemma_spec, gemma_26b_spec
from puripuly_heart.core.local_translation.runtime import (
    ManagedGemmaRuntimeError,
    ManagedGemmaRuntimeOwner,
)
from puripuly_heart.core.local_translation.runtime_profile import GemmaRuntimePaths
from puripuly_heart.providers.llm.managed_gemma import (
    HttpxManagedGemmaTransport,
    ManagedGemmaLLMProvider,
)


class ProcessBoundary:
    def __init__(self):
        self.returncode = None
        self.exited = asyncio.Event()

    def terminate(self):
        self.returncode = 0
        self.exited.set()

    def kill(self):
        self.returncode = -9
        self.exited.set()

    async def wait(self):
        await self.exited.wait()
        return self.returncode


@dataclass
class CompletionServer:
    started: asyncio.Queue = field(default_factory=asyncio.Queue)
    received: asyncio.Queue = field(default_factory=asyncio.Queue)
    snapshots: asyncio.Queue = field(default_factory=asyncio.Queue)
    admission_gates: dict[str, asyncio.Event] = field(default_factory=dict)
    disconnects: dict[str, asyncio.Event] = field(default_factory=dict)
    released: dict[str, asyncio.Event] = field(default_factory=dict)
    response_gates: dict[str, asyncio.Event] = field(default_factory=dict)
    template_gates: dict[str, asyncio.Event] = field(default_factory=dict)
    templates_held: asyncio.Queue = field(default_factory=asyncio.Queue)
    gates: dict[str, asyncio.Event] = field(default_factory=dict)
    active: dict[int, str] = field(default_factory=dict)
    task_ids: dict[int, int] = field(default_factory=dict)
    next_task: int = 0
    commands: list[tuple[str, ...]] = field(default_factory=list)
    peak_active: int = 0
    prefix_calls: int = 0
    prefix_drop_gate: asyncio.Event | None = None
    prefix_held: asyncio.Queue = field(default_factory=asyncio.Queue)
    uncertain_prefix_slot: int | None = None
    failures: set[str] = field(default_factory=set)
    settlement_gates: dict[str, asyncio.Event] = field(default_factory=dict)
    settlement_observed: asyncio.Event = field(default_factory=asyncio.Event)
    slots_status: int = 200
    slots_gate: asyncio.Event | None = None
    slots_gets: int = 0
    block_slots_after: int = 0
    slots_held: asyncio.Event = field(default_factory=asyncio.Event)
    drop_slots: bool = False
    omit_task_ids: bool = False
    dropped: set[str] = field(default_factory=set)

    async def complete(self, reader, body):
        text = body["prompt"].split("<input>\n", 1)[1].split("\n</input>", 1)[0]
        slot = body["id_slot"]
        disconnected = self.disconnects[text] = asyncio.Event()
        self.released[text] = asyncio.Event()
        self.gates[text] = asyncio.Event()

        async def observe_disconnect():
            with suppress(ConnectionError):
                await reader.read(1)
            disconnected.set()

        disconnect = asyncio.create_task(observe_disconnect())
        finish = asyncio.create_task(self.gates[text].wait())
        try:
            self.received.put_nowait((text, slot))
            if gate := self.admission_gates.get(text):
                await gate.wait()
            assert slot not in self.active
            self.task_ids[slot] = self.next_task
            self.next_task += 1
            self.active[slot] = text
            self.peak_active = max(self.peak_active, len(self.active))
            self.started.put_nowait((text, slot))
            await asyncio.wait((finish, disconnect), return_when=asyncio.FIRST_COMPLETED)
            if disconnect.done():
                if gate := self.settlement_gates.get(text):
                    await gate.wait()
                if self.active.get(slot) == text:
                    del self.active[slot]
                self.released[text].set()
                return None
            if text in self.dropped:
                return None
            if text in self.failures:
                return 503, {"error": "controlled request failure"}
            del self.active[slot]
            self.released[text].set()
            if gate := self.response_gates.get(text):
                await gate.wait()
            return 200, {
                "content": f"translated:{text}",
                "timings": {
                    "prompt_n": 12,
                    "cache_n": 8,
                    "predicted_n": 4,
                    "prompt_ms": 1.0,
                    "predicted_ms": 2.0,
                },
            }
        finally:
            for task in (finish, disconnect):
                task.cancel()
            await asyncio.gather(finish, disconnect, return_exceptions=True)

    async def handle(self, reader, writer):
        try:
            headers = (await reader.readuntil(b"\r\n\r\n")).decode()
            method, path, _protocol = headers.splitlines()[0].split()
            length = next(
                (
                    int(line.split(":", 1)[1])
                    for line in headers.splitlines()[1:]
                    if line.lower().startswith("content-length:")
                ),
                0,
            )
            body = json.loads(await reader.readexactly(length)) if length else {}
            status = 200
            if path == "/health":
                payload = {"status": "ok"}
            elif path == "/apply-template":
                payload = {"prompt": body["messages"][1]["content"]}
                if gate := self.template_gates.get(payload["prompt"]):
                    self.templates_held.put_nowait(payload["prompt"])
                    await gate.wait()
            elif path == "/slots":
                self.settlement_observed.set()
                self.slots_gets += 1
                if self.slots_gate is not None and self.slots_gets > self.block_slots_after:
                    self.slots_held.set()
                    await self.slots_gate.wait()
                if self.drop_slots:
                    return
                status = self.slots_status
                for slot, text in tuple(self.active.items()):
                    gate = self.settlement_gates.get(text)
                    if text in self.failures and gate is not None and gate.is_set():
                        del self.active[slot]
                payload = [{"id": slot, "is_processing": slot in self.active} for slot in range(3)]
                if not self.omit_task_ids:
                    for slot, task_id in self.task_ids.items():
                        payload[slot]["id_task"] = task_id
                self.snapshots.put_nowait(payload)
            elif path == "/completion" and body.get("n_predict") == 1:
                self.prefix_calls += 1
                assert body["id_slot"] not in self.active
                if self.prefix_drop_gate is not None:
                    self.uncertain_prefix_slot = body["id_slot"]
                    self.prefix_held.put_nowait(body["id_slot"])
                    await self.prefix_drop_gate.wait()
                    self.prefix_drop_gate = None
                    return
                self.task_ids[body["id_slot"]] = self.next_task
                self.next_task += 1
                payload = {"content": "prefix", "timings": {}}
            elif path == "/completion":
                response = await self.complete(reader, body)
                if response is None:
                    return
                status, payload = response
            else:
                raise AssertionError((method, path))
            encoded = json.dumps(payload).encode()
            writer.write(
                f"HTTP/1.1 {status} Result\r\nContent-Type: application/json\r\n"
                f"Content-Length: {len(encoded)}\r\nConnection: close\r\n\r\n".encode() + encoded
            )
            with suppress(ConnectionError):
                await writer.drain()
        finally:
            writer.close()
            with suppress(ConnectionError):
                await writer.wait_closed()


@pytest.fixture
async def loopback_runtime(tmp_path):
    boundary = CompletionServer()
    server = await asyncio.start_server(boundary.handle, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    executable = tmp_path / "llama-server.exe"
    executable.write_bytes(b"controlled process boundary")
    process = ProcessBoundary()

    async def provision(**kwargs):
        return None

    async def version(_executable):
        return None

    async def launch(command, cwd):
        boundary.commands.append(command)
        if len(boundary.commands) > 1:
            boundary.active.clear()
            boundary.task_ids.clear()
            boundary.uncertain_prefix_slot = None
            return ProcessBoundary()
        return process

    owner = ManagedGemmaRuntimeOwner(
        install_dir=tmp_path,
        runtime_paths=GemmaRuntimePaths(executable, executable),
        provisioner=provision,
        process_factory=launch,
        version_validator=version,
        transport_factory=lambda url: HttpxManagedGemmaTransport(
            url, timeout=5, poll_interval_s=0.01
        ),
        port_allocator=lambda: port,
        shutdown_timeout_s=0.1,
    )
    try:
        yield boundary, owner, process
    finally:
        for gate in (
            *boundary.gates.values(),
            *boundary.admission_gates.values(),
            *boundary.settlement_gates.values(),
            *boundary.response_gates.values(),
            *boundary.template_gates.values(),
            boundary.slots_gate,
            boundary.prefix_drop_gate,
        ):
            if gate is not None:
                gate.set()
        try:
            await asyncio.wait_for(owner.close(), 2)
        finally:
            server.close()
            server.close_clients()
            await asyncio.wait_for(server.wait_closed(), 2)


def translate(provider, text, *, reverse=False):
    utterance_id = uuid4()
    task = asyncio.create_task(
        provider.translate(
            utterance_id=utterance_id,
            text=text,
            system_prompt="translate",
            source_language="en" if reverse else "ko",
            target_language="ko" if reverse else "en",
        )
    )
    return utterance_id, task


@pytest.mark.asyncio
@pytest.mark.parametrize("spec", [e4b_gemma_spec(), gemma_26b_spec()], ids=["e4b", "26b"])
async def test_real_http_cancellation_closes_only_its_request_and_drains_native_slot(
    loopback_runtime,
    spec,
):
    server, owner, process = loopback_runtime
    provider = ManagedGemmaLLMProvider(runtime=owner, backend="gpu", spec=spec)
    server.settlement_gates["cancelled"] = asyncio.Event()
    _, cancelled = translate(provider, "cancelled")
    _, cancelled_slot = await asyncio.wait_for(server.started.get(), 2)
    assert provider.preview_available
    valid_id, valid = translate(provider, "valid", reverse=True)
    _, valid_slot = await asyncio.wait_for(server.started.get(), 2)
    assert not provider.preview_available
    assert valid_slot != cancelled_slot
    assert not server.settlement_observed.is_set()
    cancelled.cancel()
    await asyncio.wait_for(server.disconnects["cancelled"].wait(), 2)
    assert server.active[cancelled_slot] == "cancelled"
    cancelled.cancel()
    manual_id, manual = translate(provider, "manual")
    await asyncio.sleep(0)
    assert not cancelled.done()
    assert server.peak_active == 2
    server.gates["valid"].set()
    result = await asyncio.wait_for(valid, 2)
    assert (result.utterance_id, result.text) == (valid_id, "translated:valid")
    _, manual_slot = await asyncio.wait_for(server.started.get(), 2)
    assert manual_slot != cancelled_slot
    server.gates["manual"].set()
    result = await asyncio.wait_for(manual, 2)
    assert (result.utterance_id, result.text) == (manual_id, "translated:manual")
    assert not cancelled.done()
    assert not server.disconnects["valid"].is_set()
    server.settlement_gates["cancelled"].set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(cancelled, 2)
    _, fresh = translate(provider, "fresh")
    assert await asyncio.wait_for(server.started.get(), 2) == ("fresh", cancelled_slot)
    server.gates["fresh"].set()
    assert (await asyncio.wait_for(fresh, 2)).text == "translated:fresh"
    assert server.prefix_calls == 3
    assert server.active == {}
    assert server.peak_active == 2
    assert len(server.commands) == 1
    assert process.returncode is None


@pytest.mark.asyncio
async def test_real_http_failure_retains_slot_until_idle_without_stopping_valid_work(
    loopback_runtime,
):
    import httpx

    server, owner, process = loopback_runtime
    provider = ManagedGemmaLLMProvider(runtime=owner, backend="gpu")
    server.failures.add("failed")
    server.settlement_gates["failed"] = asyncio.Event()
    _, failed = translate(provider, "failed")
    _, failed_slot = await asyncio.wait_for(server.started.get(), 2)
    valid_id, valid = translate(provider, "valid", reverse=True)
    await asyncio.wait_for(server.started.get(), 2)
    server.gates["failed"].set()
    await asyncio.wait_for(server.settlement_observed.wait(), 2)
    assert not failed.done()
    server.gates["valid"].set()
    result = await asyncio.wait_for(valid, 2)
    assert (result.utterance_id, result.text) == (valid_id, "translated:valid")
    assert server.active == {failed_slot: "failed"}
    server.settlement_gates["failed"].set()
    with pytest.raises(httpx.HTTPStatusError):
        await asyncio.wait_for(failed, 2)
    _, reuse = translate(provider, "reuse")
    await asyncio.wait_for(server.started.get(), 2)
    server.gates["reuse"].set()
    assert (await asyncio.wait_for(reuse, 2)).text == "translated:reuse"
    assert process.returncode is None
    assert len(server.commands) == 1


@pytest.mark.asyncio
async def test_cancel_queued_completion_waits_for_active_identity_before_socket_close(
    loopback_runtime,
):
    server, owner, process = loopback_runtime
    provider = ManagedGemmaLLMProvider(runtime=owner, backend="cpu")
    server.admission_gates["queued"] = asyncio.Event()
    server.settlement_gates["queued"] = asyncio.Event()
    _, queued = translate(provider, "queued")
    _, slot = await asyncio.wait_for(server.received.get(), 2)
    assert not provider.preview_available
    queued.cancel()
    idle = (await asyncio.wait_for(server.snapshots.get(), 2))[slot]
    assert not idle["is_processing"]
    assert "id_task" in idle
    assert not server.disconnects["queued"].is_set()
    assert not queued.done()
    _, fresh = translate(provider, "fresh")
    server.admission_gates["queued"].set()
    assert await asyncio.wait_for(server.started.get(), 2) == ("queued", slot)
    await asyncio.wait_for(server.disconnects["queued"].wait(), 2)
    assert not queued.done()
    assert server.received.empty()
    server.settlement_gates["queued"].set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(queued, 2)
    assert await asyncio.wait_for(server.started.get(), 2) == ("fresh", slot)
    server.gates["fresh"].set()
    assert (await asyncio.wait_for(fresh, 2)).text == "translated:fresh"
    assert server.prefix_calls == 1
    assert process.returncode is None


@pytest.mark.asyncio
async def test_cancel_while_templating_does_not_admit_a_native_completion(loopback_runtime):
    server, owner, process = loopback_runtime
    provider = ManagedGemmaLLMProvider(runtime=owner, backend="cpu")
    prompt = "<input>\nretired\n</input>"
    server.template_gates[prompt] = asyncio.Event()
    _, retired = translate(provider, "retired")
    await asyncio.wait_for(server.templates_held.get(), 2)
    retired.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(retired, 2)
    _, fresh = translate(provider, "fresh")
    server.template_gates[prompt].set()
    assert (await asyncio.wait_for(server.started.get(), 2))[0] == "fresh"
    server.gates["fresh"].set()
    assert (await asyncio.wait_for(fresh, 2)).text == "translated:fresh"
    assert server.prefix_calls == 1
    assert not server.settlement_observed.is_set()
    assert process.returncode is None


@pytest.mark.asyncio
@pytest.mark.parametrize("observer", ["delayed", "failed", "missing-id"])
async def test_cancel_observation_without_active_proof_allows_normal_completion(
    loopback_runtime, observer, monkeypatch
):
    server, owner, process = loopback_runtime
    provider = ManagedGemmaLLMProvider(runtime=owner, backend="cpu")
    if observer == "delayed":
        server.slots_gate = asyncio.Event()
        monkeypatch.setattr("puripuly_heart.providers.llm.managed_gemma._RETIREMENT_PROBE_S", 10.0)
    elif observer == "failed":
        server.slots_status = 503
    else:
        server.omit_task_ids = True
    _, retired = translate(provider, "retired")
    _, slot = await asyncio.wait_for(server.started.get(), 2)
    retired.cancel()
    await asyncio.wait_for(server.settlement_observed.wait(), 2)
    if observer != "delayed":
        await asyncio.wait_for(server.snapshots.get(), 2)
    assert not server.disconnects["retired"].is_set()
    assert not retired.done()
    server.gates["retired"].set()
    await asyncio.wait_for(server.released["retired"].wait(), 2)
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(retired, 2)
    assert not server.disconnects["retired"].is_set()
    _, fresh = translate(provider, "fresh")
    assert await asyncio.wait_for(server.started.get(), 2) == ("fresh", slot)
    server.gates["fresh"].set()
    assert (await asyncio.wait_for(fresh, 2)).text == "translated:fresh"
    assert process.returncode is None


@pytest.mark.asyncio
async def test_cancel_after_native_completion_does_not_close_unread_response(loopback_runtime):
    server, owner, process = loopback_runtime
    provider = ManagedGemmaLLMProvider(runtime=owner, backend="cpu")
    server.response_gates["retired"] = asyncio.Event()
    _, retired = translate(provider, "retired")
    _, slot = await asyncio.wait_for(server.started.get(), 2)
    server.gates["retired"].set()
    await asyncio.wait_for(server.released["retired"].wait(), 2)
    retired.cancel()
    snapshot = (await asyncio.wait_for(server.snapshots.get(), 2))[slot]
    assert snapshot == {"id": slot, "is_processing": False, "id_task": server.task_ids[slot]}
    assert not server.disconnects["retired"].is_set()
    assert not retired.done()
    server.response_gates["retired"].set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(retired, 2)
    assert not server.disconnects["retired"].is_set()
    assert process.returncode is None


@pytest.mark.asyncio
@pytest.mark.parametrize("lifecycle", ["close", "replace"])
async def test_lifecycle_does_not_reuse_child_until_targeted_cancel_settles(
    loopback_runtime, lifecycle
):
    server, owner, original = loopback_runtime
    provider = ManagedGemmaLLMProvider(runtime=owner, backend="gpu")
    server.settlement_gates["retired"] = asyncio.Event()
    _, retired = translate(provider, "retired")
    await asyncio.wait_for(server.started.get(), 2)
    retired.cancel()
    await asyncio.wait_for(server.disconnects["retired"].wait(), 2)
    if lifecycle == "close":
        transition = asyncio.create_task(owner.close())
    else:
        transition = asyncio.create_task(
            owner.prepare(
                backend="cpu",
                system_prompt="translate",
                source_language="ko",
                target_language="en",
            )
        )
    await asyncio.sleep(0)
    assert not transition.done()
    assert not retired.done()
    assert original.returncode is None
    assert len(server.commands) == 1
    server.settlement_gates["retired"].set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(retired, 2)
    await asyncio.wait_for(transition, 2)
    assert original.returncode == 0
    if lifecycle == "close":
        assert len(server.commands) == 1
        assert owner.readiness is None
    else:
        assert len(server.commands) == 2
        provider = ManagedGemmaLLMProvider(runtime=owner, backend="cpu")
        _, fresh = translate(provider, "fresh")
        await asyncio.wait_for(server.started.get(), 2)
        server.gates["fresh"].set()
        assert (await asyncio.wait_for(fresh, 2)).text == "translated:fresh"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "next_backend"),
    [
        ("idle-observer", "gpu"),
        ("changed-id", "gpu"),
        ("ambiguous-post", "gpu"),
        ("silent-observer", "gpu"),
        ("idle-observer", "cpu"),
    ],
)
async def test_uncertain_completion_fences_reuse_and_only_replacement_rejects_neighbor(
    loopback_runtime, failure, next_backend
):
    import httpx

    server, owner, original = loopback_runtime
    provider = ManagedGemmaLLMProvider(runtime=owner, backend="gpu")
    server.settlement_gates["retired"] = asyncio.Event()
    if failure == "silent-observer":
        server.slots_gate = asyncio.Event()
        server.block_slots_after = 1
    _, retired = translate(provider, "retired")
    _, retired_slot = await asyncio.wait_for(server.started.get(), 2)
    _, neighbor = translate(provider, "neighbor", reverse=True)
    await asyncio.wait_for(server.started.get(), 2)
    if failure != "ambiguous-post":
        retired.cancel()
        await asyncio.wait_for(server.disconnects["retired"].wait(), 2)
        if failure == "changed-id":
            server.task_ids[retired_slot] += 100
        elif failure == "silent-observer":
            await asyncio.wait_for(server.slots_held.wait(), 2)
            assert not retired.done()
        else:
            server.slots_status = 503
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(asyncio.shield(retired), 4)
        cleanup = next(item for item in owner.diagnostics if item.operation == "slot_cleanup")
        if failure == "silent-observer":
            assert cleanup.fields["exception_class"] == "TimeoutError"
        assert server.active[retired_slot] == "retired"
    else:
        server.dropped.add("retired")
        server.gates["retired"].set()
        with pytest.raises(httpx.RemoteProtocolError):
            await asyncio.wait_for(retired, 2)
        assert not server.settlement_observed.is_set()

    replacement = asyncio.create_task(
        owner.prepare(
            backend=next_backend,
            source_language="ko",
            target_language="en",
            system_prompt="translate",
        )
    )
    await asyncio.sleep(0)
    assert len(server.commands) == 1
    assert original.returncode is None
    assert owner.readiness is None
    assert not replacement.done()
    assert not server.disconnects["neighbor"].is_set()
    server.gates["neighbor"].set()
    if next_backend == "gpu":
        assert (await asyncio.wait_for(neighbor, 2)).text == "translated:neighbor"
    else:
        with pytest.raises(ManagedGemmaRuntimeError, match="superseded by runtime change"):
            await asyncio.wait_for(neighbor, 2)
    readiness = await asyncio.wait_for(replacement, 2)
    assert readiness.effective_backend == ("vulkan" if next_backend == "gpu" else "cpu")
    provider = ManagedGemmaLLMProvider(runtime=owner, backend=next_backend)
    _, fresh = translate(provider, "fresh")
    assert (await asyncio.wait_for(server.started.get(), 2))[0] == "fresh"
    server.gates["fresh"].set()
    assert (await asyncio.wait_for(fresh, 2)).text == "translated:fresh"
    assert original.returncode == 0
    assert len(server.commands) == 2


@pytest.mark.asyncio
async def test_child_exit_during_targeted_settlement_rejects_old_work_and_recovers(
    loopback_runtime,
):
    import httpx

    server, owner, original = loopback_runtime
    provider = ManagedGemmaLLMProvider(runtime=owner, backend="gpu")
    server.settlement_gates["retired"] = asyncio.Event()
    server.slots_gate = asyncio.Event()
    server.block_slots_after = 1
    _, retired = translate(provider, "retired")
    await asyncio.wait_for(server.started.get(), 2)
    _, neighbor = translate(provider, "neighbor", reverse=True)
    await asyncio.wait_for(server.started.get(), 2)
    retired.cancel()
    await asyncio.wait_for(server.disconnects["retired"].wait(), 2)
    await asyncio.wait_for(server.slots_held.wait(), 2)
    original.kill()
    server.drop_slots = True
    server.slots_gate.set()
    server.dropped.add("neighbor")
    server.gates["neighbor"].set()
    assert owner.readiness is None
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(asyncio.shield(retired), 2)
    with pytest.raises(httpx.RemoteProtocolError):
        await asyncio.wait_for(neighbor, 2)

    _, fresh = translate(provider, "fresh")
    assert (await asyncio.wait_for(server.started.get(), 2))[0] == "fresh"
    assert len(server.commands) == 2
    server.gates["fresh"].set()
    assert (await asyncio.wait_for(fresh, 2)).text == "translated:fresh"


@pytest.mark.asyncio
@pytest.mark.parametrize("next_backend", ["gpu", "cpu"], ids=["recover", "replace"])
async def test_cancelled_prefix_with_ambiguous_dispatch_cannot_share_child_with_new_translation(
    loopback_runtime, next_backend
):
    import httpx

    server, owner, original = loopback_runtime
    provider = ManagedGemmaLLMProvider(runtime=owner, backend="gpu")
    _, neighbor = translate(provider, "neighbor")
    _, neighbor_slot = await asyncio.wait_for(server.started.get(), 2)
    server.prefix_drop_gate = asyncio.Event()
    _, retired = translate(provider, "retired", reverse=True)
    prefix_slot = await asyncio.wait_for(server.prefix_held.get(), 2)
    assert prefix_slot != neighbor_slot
    retired.cancel()
    await asyncio.sleep(0)
    assert not retired.done()

    (command,) = server.commands
    port = command[command.index("--port") + 1]
    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", trust_env=False) as client:
        slots = (await client.get("/slots")).raise_for_status().json()
    assert slots[neighbor_slot]["is_processing"]
    assert not slots[prefix_slot]["is_processing"]
    server.prefix_drop_gate.set()
    with pytest.raises(BaseExceptionGroup) as cancellation:
        await asyncio.wait_for(asyncio.shield(retired), 2)
    assert any(isinstance(exc, asyncio.CancelledError) for exc in cancellation.value.exceptions)
    assert any(isinstance(exc, httpx.RemoteProtocolError) for exc in cancellation.value.exceptions)
    assert server.uncertain_prefix_slot == prefix_slot
    assert server.slots_gets == 1

    next_provider = ManagedGemmaLLMProvider(runtime=owner, backend=next_backend)
    _, fresh = translate(next_provider, "fresh", reverse=True)
    await asyncio.sleep(0)
    assert owner.readiness is None
    assert len(server.commands) == 1
    assert not server.disconnects["neighbor"].is_set()
    server.gates["neighbor"].set()
    if next_backend == "gpu":
        assert (await asyncio.wait_for(neighbor, 2)).text == "translated:neighbor"
    else:
        with pytest.raises(ManagedGemmaRuntimeError, match="superseded by runtime change"):
            await asyncio.wait_for(neighbor, 2)
    assert (await asyncio.wait_for(server.started.get(), 2))[0] == "fresh"
    assert original.returncode == 0
    assert len(server.commands) == 2
    assert server.uncertain_prefix_slot is None
    server.gates["fresh"].set()
    assert (await asyncio.wait_for(fresh, 2)).text == "translated:fresh"
