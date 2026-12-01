from __future__ import annotations

import asyncio
import ipaddress
import json
import os
import re
import socket
import subprocess
import sys
import time
from contextlib import aclosing
from dataclasses import asdict, replace
from pathlib import Path
from uuid import uuid4

import httpx

from run import (LOW_COMMIT_MIB, LOW_RAM_MIB, MIB, MODELS, PINS, PRESSURE_SECONDS,
                 ROOT, Journal, SafetyRefusal, configure, digest, memory, prelaunch, psutil)

from run import GPU_26B_MARGIN_BYTES, SAMPLER

def isolate_network(emit):
    def allowed(host):
        if host in (None, "", "localhost", b"localhost"):
            return True
        try:
            return ipaddress.ip_address(host.decode() if isinstance(host, bytes) else host).is_loopback
        except ValueError:
            return False

    def deny(operation):
        emit("non_loopback_blocked", operation=operation)
        raise PermissionError("isolated proof allows only loopback networking")

    resolve = socket.getaddrinfo

    def guarded_resolve(host, *args, **kwargs):
        if not allowed(host):
            deny("getaddrinfo")
        return resolve(host, *args, **kwargs)

    def guard(original):
        def guarded(handle, address, *args, **kwargs):
            if not isinstance(address, tuple) or not allowed(address[0]):
                deny(original.__name__)
            return original(handle, address, *args, **kwargs)
        return guarded

    socket.getaddrinfo = guarded_resolve
    socket.socket.connect = guard(socket.socket.connect)
    socket.socket.connect_ex = guard(socket.socket.connect_ex)
    sendto = socket.socket.sendto

    def guarded_sendto(handle, *args):
        address = args[-1]
        if not isinstance(address, tuple) or not allowed(address[0]):
            deny("sendto")
        return sendto(handle, *args)

    socket.socket.sendto = guarded_sendto


def stage(job, config, port, emit):
    from puripuly_heart.app.adapters.settings_vnext_canonical_persistence import SettingsVNextCanonicalPersistenceAdapter
    from puripuly_heart.app.wiring.wiring_secrets_factory import create_secret_store
    from puripuly_heart.config.settings_vnext.defaults import new_settings_for_first_run
    from puripuly_heart.config.settings_vnext.schema import SecretsIntent, with_telemetry_enabled
    from puripuly_heart.core.local_translation.assets import (
        default_gemma_install_dir, e4b_gemma_spec, gemma_26b_spec, validate_gemma_install,
    )

    model = job["model"]
    spec = gemma_26b_spec() if model == "gemma26b" else e4b_gemma_spec()
    model_data = job["models"][model]
    assets = [model_data] if model == "gemma26b" else [model_data, job["models"]["e4b_draft"]]
    destination = default_gemma_install_dir(spec)
    for artifact, expected in zip(assets, spec.assets, strict=True):
        path = Path(artifact["path"])
        if path.name != expected.filename or path.stat().st_size != expected.size_bytes or artifact["sha256"] != expected.sha256:
            raise RuntimeError("shared asset identity does not match the managed specification")
        if not job["cycle"]:
            destination.mkdir(parents=True, exist_ok=True)
            os.link(path, destination / path.name)
        if not (destination / path.name).samefile(path):
            raise RuntimeError("isolated install is no longer the staged hardlink")
    manifest = Path(model_data["manifest_path"])
    if not job["cycle"]:
        (destination / "installed-manifest.json").write_bytes(manifest.read_bytes())
    validate_gemma_install(destination, spec=spec, verify_checksums=False)
    emit("managed_assets", model_id=spec.model_id, model_revision=spec.revision, artifacts=[asdict(entry) for entry in spec.assets], manifest_sha256=digest(manifest), integrity_boundary="shared verified assets; staged as hardlinks, validated by managed manifest")
    if job["cycle"]:
        return spec.model_id
    canonical = new_settings_for_first_run("en-US")
    intent = canonical.intent
    intent = replace(
        intent,
        secrets=SecretsIntent("encrypted_file", "isolated-secrets.json"),
        translation=replace(intent.translation, model=MODELS[model], connection="cpu" if job["backend"] == "cpu" else "gpu"),
        stt=replace(intent.stt, provider="soniox"), peer_stt=replace(intent.peer_stt, provider="soniox"),
        languages=replace(intent.languages, source_language="ko", target_language="en", secondary_target_language="", peer_source_language="en", peer_target_language="ko", peer_source_mode="manual"),
        osc=replace(intent.osc, connection_mode="off", host="127.0.0.1", port=port, send_port=port,
                    chatbox_send=False, chatbox_include_source=False, activation_notice_enabled=False),
        clipboard=replace(intent.clipboard, auto_translate_enabled=False),
    )
    canonical = with_telemetry_enabled(replace(canonical, intent=intent), False)
    SettingsVNextCanonicalPersistenceAdapter().persist(config, canonical)
    store = create_secret_store(intent.secrets, config_path=config)
    store.set("soniox_api_key", "synthetic-not-a-credential-" + uuid4().hex)
    return spec.model_id


class Proof:
    def __init__(self, job, emit):
        self.job, self.emit = job, emit
        self.exe = Path(job["executable"]["path"]).resolve()
        self.children = []
        self.events = []
        self.http = []
        self.watches = []
        self.pressure = False
        self.launch_refused = False
        self.runtime = None
        self.phase = "host-startup"
        self.last_native_request = None
        self.sampler_class = None
        if job.get("adapter") and not job["dry"]:
            import types

            module = types.ModuleType("issue254_verified_metrics")
            path = Path(job["root"]) / "verified_metrics.py"
            exec(compile(path.read_bytes(), SAMPLER, "exec"), vars(module))
            self.sampler_class = module.Sampler

    def gpu_sample(self, pid):
        sampler = self.sampler_class(pid, self.job["adapter"])
        try:
            return sampler.sample()
        finally:
            sampler.close()

    async def gate_26b_device(self, command, cwd, env):
        device = command[command.index("--device") + 1]
        listed = await asyncio.create_subprocess_exec(
            command[0], "--list-devices", cwd=cwd, env=env, stdin=subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        try:
            output, _ = await asyncio.wait_for(listed.communicate(), timeout=10)
        except BaseException:
            if listed.returncode is None:
                listed.kill()
            await listed.wait()
            raise
        match = re.search(
            rf"^\s*{re.escape(device)}: [^\r\n]+ \((\d+) MiB, (\d+) MiB free\)",
            output.decode("utf-8", errors="replace"), re.MULTILINE,
        )
        capacity, budget_free = (tuple(int(value) * MIB for value in match.groups())
                                 if match and listed.returncode == 0 else (None, None))
        used = self.gpu_sample(0).get("device_gpu_dedicated_bytes")
        self.emit("device_admission", device=device, adapter=self.job["adapter"], capacity_bytes=capacity,
                  device_free_bytes=budget_free, adapter_dedicated_before_bytes=used,
                  required_headroom_bytes=GPU_26B_MARGIN_BYTES, sampler=SAMPLER)
        if capacity is None or used is None or min(budget_free, capacity - used) < GPU_26B_MARGIN_BYTES:
            raise SafetyRefusal("26B matched adapter capacity/available dedicated memory gate not met")

    def instrument(self):
        from puripuly_heart.composition import application_runtime as composition
        from puripuly_heart.core.audio import process_identity
        from puripuly_heart.app.adapters.vrchat_osc_presence import PsutilVrchatOscPresenceAdapter
        from puripuly_heart.core.osc.vrchat_osc_presence_contract import VrchatOscPresence
        from puripuly_heart.core.local_translation import runtime, runtime_profile
        from puripuly_heart.core.llm.latency import current_request
        from puripuly_heart.providers.llm.managed_gemma import HttpxManagedGemmaTransport

        for adapter in (process_identity.WindowsCurrentUserProcessSnapshots, process_identity.PsutilCurrentUserProcessSnapshots):
            adapter.snapshots = lambda self: ()

        async def absent(*args, **kwargs):
            return VrchatOscPresence(vrchat_running=False, osc_listening=False)

        PsutilVrchatOscPresenceAdapter.observe = absent
        build = self.job["build"]
        commit = PINS[build]
        if (runtime.LLAMA_CPP_BUILD, runtime.LLAMA_CPP_COMMIT) != ("b11537", PINS["b11537"]):
            raise RuntimeError("source runtime no longer matches the reviewed pin")
        runtime.LLAMA_CPP_BUILD, runtime.LLAMA_CPP_COMMIT = build, commit
        build_command = runtime.build_gemma_server_command
        create = composition.create_managed_gemma_runtime
        proof = self

        def command(**kwargs):
            if kwargs["executable"].resolve() != proof.exe:
                raise RuntimeError("refusing unpinned or fallback execution")
            return configure(build_command(**kwargs), proof.job["edits"])

        runtime.build_gemma_server_command = command

        class ObservedTransport(HttpxManagedGemmaTransport):
            def _require_client(self):
                first = self._client is None
                client = super()._require_client()
                if first:
                    client.event_hooks["request"].append(self.on_request)
                    client.event_hooks["response"].append(self.on_response)
                return client

            async def on_request(self, request):
                path = request.url.path
                if path != "/completion" and not path.startswith("/slots/"):
                    return
                call = current_request()
                payload = json.loads(request.content)
                prompt = payload.pop("prompt", "")
                request.extensions["issue541"] = proof.emit(
                    "native_request", step=proof.phase, path=path, action=request.url.params.get("action"),
                    turn=str(call.utterance_id) if call else None, channel=call.channel if call else None,
                    parent_turn=str(call.parent_utterance_id) if call and call.parent_utterance_id else None,
                    languages=[call.source_language, call.target_language] if call else None,
                    context_chars=call.context_chars if call else None,
                    prompt_sha256=proof.hash_text(prompt) if prompt else None, params=payload,
                )
                if path == "/completion" and call and payload.get("n_predict") != 1:
                    proof.last_native_request = request.extensions["issue541"]

            async def on_response(self, response):
                row = response.request.extensions.get("issue541")
                if row is None:
                    return
                await response.aread()
                payload = response.json() if response.is_success else {}
                result = proof.emit(
                    "native_response", step=row["step"], path=row["path"], action=row["action"],
                    turn=row["turn"], channel=row["channel"], started=row["t"], status=response.status_code,
                    parent_turn=row["parent_turn"], languages=row["languages"], context_chars=row["context_chars"],
                    slot=row["params"].get("id_slot"), stop_type=payload.get("stop_type"),
                    timings=payload.get("timings"), evaluated=payload.get("tokens_evaluated"),
                    cache_n=payload.get("tokens_cached"), generation_settings={key: payload.get("generation_settings", {}).get(key) for key in ("seed", "temperature", "n_predict")},
                )
                proof.http.append(result)

            async def wait_until_ready(self, *, timeout_s):
                started = time.perf_counter()
                await super().wait_until_ready(timeout_s=timeout_s)
                proof.emit("health_ready", health_poll_started=started)

        def owner(**kwargs):
            service = create(**kwargs)
            absent_path = Path(proof.job["root"]) / "no-fallback" / "llama-server.exe"
            cpu = proof.job["backend"] == "cpu"
            service._runtime_paths = runtime_profile.GemmaRuntimePaths(proof.exe if cpu else absent_path, absent_path if cpu else proof.exe)

            async def validated(path):
                if path.resolve() != proof.exe or digest(path) != proof.job["executable"]["sha256"]:
                    raise RuntimeError("runtime executable disagrees with the experiment pin")
                await runtime.validate_gemma_runtime_version(path)
                proof.emit("runtime_pin_accepted", build=build, commit=commit, executable_sha256=proof.job["executable"]["sha256"])

            service._version_validator = validated
            service._process_factory = proof.spawn
            service._transport_factory = ObservedTransport
            proof.runtime = service
            return service

        composition.create_managed_gemma_runtime = owner

    @staticmethod
    def hash_text(value):
        import hashlib
        return hashlib.sha256(value.encode()).hexdigest()

    async def spawn(self, command, cwd):
        from puripuly_heart.core.local_translation.runtime import _managed_process_environment

        if self.job["dry"] or self.children:
            raise RuntimeError("dry host or unexpected second model launch")
        env = _managed_process_environment()
        try:
            if self.job["model"] == "gemma26b":
                await self.gate_26b_device(command, cwd, env)
            prelaunch(self.job["model"], self.emit)
        except SafetyRefusal:
            self.launch_refused = True
            raise
        if "--offline" not in command or not Path(cwd).resolve().is_relative_to(self.job["root"]):
            raise RuntimeError("unisolated native argv or working directory")
        port = int(command[command.index("--port") + 1])
        logfile = Path(self.job["root"]) / f"native-{self.job['cycle']}.log"
        with logfile.open("wb") as stream:
            process = await asyncio.create_subprocess_exec(
                *command, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                stdout=stream, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW,
            )
        self.children.append((process, logfile, cwd))
        observer = psutil.Process(process.pid)
        effective = [str(arg).replace(str(self.job["root"]), "<scratch>").replace(str(self.exe.parent), "<package>") for arg in command]
        self.emit("native_spawn", pid=process.pid, created=observer.create_time(), port=port, argv=effective)
        self.watches.append(asyncio.create_task(self.watch(process, observer)))
        return process

    async def watch(self, process, observer):
        low_ram = low_commit = None
        minimum_ram = minimum_commit = None
        max_ws = max_private = 0
        samples = 0
        cpu_seconds = None
        try:
            while process.returncode is None:
                now = time.perf_counter()
                state = memory()
                samples += 1
                minimum_ram = min(minimum_ram, state["ram"]) if minimum_ram is not None else state["ram"]
                minimum_commit = min(minimum_commit, state["commit_headroom"]) if minimum_commit is not None else state["commit_headroom"]
                low_ram = (low_ram or now) if state["ram"] < LOW_RAM_MIB * MIB else None
                low_commit = (low_commit or now) if state["commit_headroom"] < LOW_COMMIT_MIB * MIB else None
                if any(start is not None and now - start >= PRESSURE_SECONDS for start in (low_ram, low_commit)):
                    self.pressure = True
                    self.emit("memory_cutoff", pid=process.pid, step=self.phase, **state)
                    if process.returncode is None:
                        try:
                            process.terminate()
                        except ProcessLookupError:
                            pass
                    return
                measured = observer.memory_info()
                max_ws, max_private = max(max_ws, measured.rss), max(max_private, measured.private)
                cpu = observer.cpu_times()
                cpu_seconds = cpu.user + cpu.system
                await asyncio.sleep(0.25)
        except psutil.NoSuchProcess:
            if process.returncode is None:
                await process.wait()
        finally:
            self.emit("sampled_resources", samples=samples, nominal_interval_ms=250, min_available_ram_bytes=minimum_ram, min_commit_headroom_bytes=minimum_commit, peak_working_set_bytes=max_ws, peak_private_commit_bytes=max_private, last_cpu_user_plus_kernel_s=cpu_seconds, gpu_memory="not included in lifecycle peaks; readiness observations separate")

    async def bind(self, host, record):
        from puripuly_heart.cli.transport import follow, request

        if record is None or record.instance_id != host.instance_id:
            raise RuntimeError("isolated control instance is not discoverable")
        self.record, self.request = record, request
        self.emit("instance", pid=os.getpid(), created=psutil.Process().create_time(), port=record.port, instance=record.instance_id)

        async def consume():
            async with aclosing(follow(record, {"topics": ["translation"], "include_translations": True, "after": 0})) as stream:
                async for event in stream:
                    row = self.emit("app_translation", event=event)
                    self.events.append(row)

        self.stream = asyncio.create_task(consume())

    async def query(self, name):
        return await self.request(self.record, "query", {"name": name, "values": {}})

    async def submit(self, name, values):
        return await self.request(self.record, "submit", {"name": name, "values": values, "request_id": uuid4().hex})

    async def command(self, name, values, timeout=150):
        admitted = await self.submit(name, values)
        receipt = await self.request(self.record, "wait", {"operation_id": admitted["operation_id"], "timeout": timeout}, timeout=timeout + 3)
        self.emit("terminal_operation", command=name, admitted=admitted.get("status"), receipt=receipt)
        if self.pressure:
            raise SafetyRefusal("owned server terminated under memory cutoff")
        if not receipt.get("terminal") or receipt.get("status") != "applied":
            raise RuntimeError(f"{name} did not finish applied")
        return receipt

    async def when(self, condition, timeout=45):
        async with asyncio.timeout(timeout):
            while True:
                if self.pressure:
                    raise SafetyRefusal("owned server terminated under memory cutoff")
                if self.stream.done():
                    self.stream.result()
                    raise RuntimeError("control translation stream ended")
                result = condition()
                if result:
                    return result
                await asyncio.sleep(0.01)

    async def admit_self(self, case):
        receipt = await self.command("text.submit", {"text": case["text"]})
        if receipt["admission"] != "admitted":
            raise RuntimeError("manual Self text was not admitted")
        return {receipt["turn_id"], *receipt["child_turn_ids"]}

    async def admit_peer(self, case):
        from puripuly_heart.core.stt.backend import STTRecognitionUnit
        from puripuly_heart.domain.recognition import RecognitionStreamIdentity, RecognitionUnitIdentity

        self.peer_seq += 1
        unit = uuid4()
        identity = RecognitionUnitIdentity(RecognitionStreamIdentity("peer", self.generation, 1, "synthetic-541", ("prepared-input",)), unit, self.peer_seq)
        await self.access.peer_vad.handle_recognition_unit(STTRecognitionUnit(identity=identity, text=case["text"]))
        self.emit("peer_prepared_unit", unit=str(unit), ordinal=self.peer_seq, case=case["id"])
        return {str(unit)} | {
            str(key) for key, bundle in self.access.peer_vad.runtime.utterances.items()
            if bundle.final is not None and any(origin.identity.unit_id == unit for origin in bundle.final.recognition_origins)
        }

    async def result(self, ids, case, channel, began):
        event = (await self.when(lambda: next((row for row in self.events if row["event"].get("utterance_id") in ids and row["event"].get("channel") == channel), None)))["event"]
        native = next((row for row in reversed(self.http) if (row["turn"] in ids or row["parent_turn"] in ids) and row["path"] == "/completion" and row["channel"] == channel), None)
        text = event.get("text", "")
        if not native or not text.strip():
            raise RuntimeError("completion lacks associated nonempty authentic native translation")
        if native["languages"] != [case["source"], case["target"]]:
            raise RuntimeError("managed request language pair differs from the corpus case")
        lint = [tag for tag in ("<think", "</think", "<start_of_turn>", "<end_of_turn>", "<|", "```") if tag in text.casefold()]
        self.emit("result", step=self.phase, case=case["id"], source=case["text"], expect=case["expect"], channel=channel, event_sequence=event["sequence"], utterance=event["utterance_id"], text=text, format_flags=lint, copied_source=text.strip().casefold() == case["text"].strip().casefold(), wall_ms=(time.perf_counter() - began) * 1000, cached_tokens=(native["timings"] or {}).get("cache_n"), slot=native["slot"])
        if lint:
            raise RuntimeError("translation output contains a forbidden formatting sentinel")
        return native

    async def one(self, channel, case):
        began = time.perf_counter()
        ids = await (self.admit_self(case) if channel == "self" else self.admit_peer(case))
        return await self.result(ids, case, channel, began)

    async def active_slots(self, client):
        response = await client.get("/slots")
        response.raise_for_status()
        return {slot["id"] for slot in response.json() if slot["is_processing"] and slot.get("params", {}).get("n_predict") != 1}

    async def workload(self, control, corpus, model_id):
        from puripuly_heart.app.wiring.wiring_translation_runtime_configuration import replace_translation_runtime_effective_flags

        state = await self.query("app.status")
        self.emit("initial_app", translation_enabled=state["translation_enabled"], capture={
            name: {key: row[key] for key in ("desired_active", "effective_active", "provider_status")}
            for name, row in state["channels"].items()
        })
        if state["translation_enabled"] or self.children or any(row["desired_active"] or row["effective_active"] for row in state["channels"].values()):
            raise RuntimeError("host did not start with inactive translation and capture")
        selection = control.settings.canonical.intent.translation
        expected = "cpu" if self.job["backend"] == "cpu" else "gpu"
        self.emit("persisted_selection", model=selection.model, connection=selection.connection)
        if (selection.model, selection.connection) != (MODELS[self.job["model"]], expected):
            raise RuntimeError("persisted app selection differs from the requested profile")
        if self.job["dry"]:
            await self.runtime._version_validator(self.exe)
            return
        self.phase = "enable"
        await self.command("translation.set", {"enabled": True})
        model = (await self.query("models.status"))["gemma"]
        ready = self.runtime.readiness
        requested = self.job["backend"]
        if (not ready or ready.effective_backend != requested or len(self.children) != 1
                or (model["state"], model["model_id"], model["backend"]) != ("ready", model_id, expected)):
            raise RuntimeError("managed model/profile has no matching native readiness; no fallback accepted")
        self.emit("effective_profile", backend=ready.effective_backend, model=model_id, identity=ready.prefix_identity, native_pid=self.children[0][0].pid)
        if requested == "vulkan":
            sample = self.gpu_sample(self.children[0][0].pid)
            dedicated = sample.get("process_gpu_dedicated_bytes")
            self.emit("gpu_ready_pid_sample", pid=self.children[0][0].pid, adapter=self.job["adapter"],
                      dedicated_bytes=dedicated, shared_bytes=sample.get("process_gpu_shared_bytes"), sampler=SAMPLER)
            if not dedicated:
                raise RuntimeError("actual managed child shows no dedicated usage on the matched Vulkan adapter")
        self.generation, self.peer_seq = 541, 0
        control.settings.set_peer_translation_enabled(True)
        replace_translation_runtime_effective_flags(self.access.translation_runtime_configuration, peer_translation_enabled=True, integrated_context_enabled=True)
        self.access.components_provider().output_runtime.activate_peer_generation(self.generation)
        self.emit("prepared_peer_boundary", capture=False, consent=False, effective_projection="synthetic Peer only; current ordered Peer translation/output owners")
        self.phase = "restart-first" if self.job["cycle"] else "first"
        first = await self.one("self", corpus["ko-en"])
        peer = await self.one("peer", corpus["en-ko"])
        if self.job["cycle"]:
            restored = [row for row in self.http if row["action"] == "restore" and row["status"] == 200]
            if len(restored) < 2 or not all((row["timings"] or {}).get("cache_n", 0) > 0 for row in (first, peer)):
                raise RuntimeError("fresh-process prefix restoration and reuse were not both observed")
            return
        self.phase = "pair"
        port = self.runtime._transport.base_url.rsplit(":", 1)[-1]
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=1, trust_env=False) as client:
            began = time.perf_counter()
            self_task = asyncio.create_task(self.one("self", corpus["ko-en-pair"]))
            peer_task = asyncio.create_task(self.one("peer", corpus["en-ko-pair"]))
            pair = asyncio.gather(self_task, peer_task)
            high = 0
            try:
                while not pair.done():
                    high = max(high, len(await self.active_slots(client)))
                    await asyncio.sleep(0.025)
                a, b = await pair
            finally:
                if not pair.done():
                    pair.cancel()
                    await asyncio.gather(pair, return_exceptions=True)
            overlap = min(a["t"], b["t"]) - max(a["started"], b["started"])
            expected_slots = 1 if requested == "cpu" else 2
            self.emit("pair", native_active_max=high, expected=expected_slots, request_overlap_ms=overlap * 1000, event_pair_ms=(time.perf_counter() - began) * 1000)
            if high != expected_slots or (requested == "cpu" and overlap > 0):
                raise RuntimeError("native observations do not establish intended admission behavior")
            if not all((row["timings"] or {}).get("cache_n", 0) > 0 for row in (a, b)):
                raise RuntimeError("warm Self/Peer prefix reuse not observed")
            self.phase = "interrupt"
            admission = await self.submit("text.submit", {"text": corpus["long-cancel"]["text"]})
            operation_id = admission["operation_id"]
            if admission["status"] not in ("accepted", "running"):
                raise RuntimeError("interrupt input was not admitted as an owned control operation")
            native = await self.when(lambda: self.last_native_request and self.last_native_request["step"] == "interrupt" and self.last_native_request, timeout=15)
            retired = {native["turn"], native["parent_turn"]} - {None}
            slot = native["params"]["id_slot"]
            async with asyncio.timeout(15):
                while slot not in (active := await self.active_slots(client)):
                    if self.pressure:
                        raise SafetyRefusal("owned server terminated under memory cutoff")
                    if any(row["turn"] == native["turn"] for row in self.http):
                        raise RuntimeError("request completed before cancellation could be exercised")
                    await asyncio.sleep(0.015)
            cancellation = self.emit("cancel_requested", operation=operation_id, retired=sorted(retired), active_native_slots=sorted(active))
            await self.access.self_vad.translation_turns.cancel_pending(channel="self")
            await self.access.self_vad.translation_turns.wait_for_idle()
            receipt = await self.request(self.record, "wait", {"operation_id": operation_id, "timeout": 15}, timeout=18)
            self.emit("cancelled_input_terminal", receipt=receipt)
            if not receipt.get("terminal") or not any(
                row["turn"] == native["turn"] and row["path"] == "/completion" and row["t"] > cancellation["t"]
                for row in self.http
            ):
                raise RuntimeError("cancelled native request did not complete settlement after the cancellation boundary")
            if await self.active_slots(client):
                raise RuntimeError("cancelled native slot did not settle")
            self.phase = "fresh-after-cancel"
            await self.one("self", corpus["ko-en-short"])
            stale = sum(row["event"].get("utterance_id") in retired for row in self.events)
            self.emit("interruption", retired=sorted(retired), stale_publications=stale, settled=True, native_pid=self.children[0][0].pid)
            if stale:
                raise RuntimeError("retired manual input published after interruption")

    async def end(self, host):
        try:
            await host.close()
        finally:
            stream = getattr(self, "stream", None)
            if stream:
                stream.cancel()
                await asyncio.gather(stream, return_exceptions=True)
            if self.watches:
                await asyncio.wait_for(asyncio.gather(*self.watches), timeout=5)
            for process, logfile, cwd in self.children:
                signals = {
                    "offloaded_layers": r"\boffloaded (\d+/\d+)",
                    "device_allocations": r"\b((?:Vulkan\d+|CPU(?:_Mapped)?)\s+\w+\s+buffer size\s*=\s*[\d.]+\s*\w+)",
                    "vulkan_selection": r"\b(?:using|selected) device (Vulkan\d+)",
                }
                native = logfile.read_text(encoding="utf-8", errors="replace")
                observed = {key: re.findall(pattern, native)[:24] for key, pattern in signals.items()}
                self.emit("native_exit", pid=process.pid, returncode=process.returncode, native_log_bytes=len(native.encode("utf-8")), startup_backend=observed, checkpoint_files={path.name: path.stat().st_size for path in cwd.glob("*.bin")})


async def lifecycle(job, emit):
    from pythonosc.osc_packet import OscPacket

    import puripuly_heart
    from puripuly_heart.cli.host import HostedApplication
    from puripuly_heart.composition import application_runtime
    from puripuly_heart.composition.headless_application import HeadlessApplicationPresentation
    from puripuly_heart.core.control_instance import acquire, discover
    from puripuly_heart.core.windows_process_ownership import retain_current_process_job

    if Path(puripuly_heart.__file__).resolve() != ROOT / "src" / "puripuly_heart" / "__init__.py":
        raise RuntimeError("host did not import the requested source checkout")
    retain_current_process_job()
    emit("source_process", pid=os.getpid(), created=psutil.Process().create_time())
    data = json.loads(Path(job["corpus"]).read_text(encoding="utf-8"))
    corpus = {row["id"]: row for row in (data["cases"] if isinstance(data, dict) else data)}
    root = Path(job["root"])
    config = root / "settings.json"
    proof = Proof(job, emit)
    proof.instrument()
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sink:
        sink.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        sink_port_file = root / "osc-sink-port"
        sink.bind(("127.0.0.1", int(sink_port_file.read_text()) if job["cycle"] else 0))
        sink_port = sink.getsockname()[1]
        if not job["cycle"]:
            sink_port_file.write_text(str(sink_port), encoding="ascii")
        sink.setblocking(False)
        model_id = stage(job, config, sink_port, emit)
        emit("host_isolation", source_import="src/puripuly_heart/__init__.py", secrets="isolated encrypted file with unused synthetic STT token", python=sys.version.split()[0], captures="off", discovery="empty controlled", telemetry=False, osc="off; owned loopback sink for manual output", osc_sink_port=sink_port, network="Python non-loopback denied; native offline")
        addresses, chatbox = [], []

        def receive(data):
            for message in OscPacket(data).messages:
                addresses.append(message.message.address)
                if message.message.address == "/chatbox/input":
                    chatbox.append(message.message.params[0].strip())

        presentation = HeadlessApplicationPresentation()
        boundary = application_runtime.compose_application_runtime(presentation=presentation, config_path=config, local_asr_evidence_sink=lambda access: setattr(proof, "access", access))
        presentation.application = boundary
        host = HostedApplication(boundary, acquire(config))
        try:
            await host.start()
            await proof.bind(host, discover(config))
            await proof.workload(boundary.control(), corpus, model_id)
            if not job["dry"]:
                async with asyncio.timeout(6):
                    while not chatbox:
                        receive(await asyncio.get_running_loop().sock_recv(sink, 65535))
            stop = await proof.submit("app.stop", {})
            emit("stop_admitted", operation=stop.get("operation_id"), status=stop.get("status"))
            await asyncio.wait_for(host.wait_for_stop(), timeout=10)
        except Exception:
            if proof.launch_refused or proof.pressure:
                raise SafetyRefusal("source lifecycle stopped under memory admission or watchdog policy") from None
            raise
        finally:
            await proof.end(host)
        while True:
            try:
                data = sink.recv(65535)
            except BlockingIOError:
                break
            receive(data)
        self_turns = {
            row["event"]["text"].strip(): row["event"]["utterance_id"]
            for row in proof.events if row["event"].get("channel") == "self"
        }
        emit("isolated_output", loopback_osc_addresses=addresses,
             matched_self_turns=[self_turns.get(text) for text in chatbox])
        if (not job["dry"] and not chatbox) or any(text not in self_turns for text in chatbox):
            raise RuntimeError("owned OSC sink lacks a matched Self output or received unrelated text")


if __name__ == "__main__":
    job = json.load(sys.stdin)
    emit = Journal(Path(job["evidence"]), f"cycle-{job['cycle']}")
    isolate_network(emit)
    sensitivity = [job["root"], str(Path(job["executable"]["path"]).parent), str(ROOT), sys.prefix, sys.base_prefix, *(str(Path(row["path"]).parent) for row in job["models"].values())]
    try:
        asyncio.run(lifecycle(job, emit))
    except BaseException as exc:
        import traceback
        detail = "".join(traceback.format_exception(exc))
        for private in sensitivity:
            detail = re.sub(re.escape(private), "<isolated-path>", detail, flags=re.IGNORECASE)
        emit("host_failure", error=type(exc).__name__, stack=detail)
        raise SystemExit(3 if isinstance(exc, SafetyRefusal) else 1)
