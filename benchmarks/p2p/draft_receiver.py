from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
import sys
from contextlib import AsyncExitStack
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher
from pathlib import Path
from time import perf_counter_ns
from urllib.parse import urlsplit
from uuid import UUID, uuid4

import httpx

from puripuly_heart.config.prompts import get_default_prompt
from puripuly_heart.core.clock import SystemClock
from puripuly_heart.core.orchestrator.channel_runtime import ChannelRuntime
from puripuly_heart.core.orchestrator.configuration import (
    TranslationRuntimeConfig,
    TranslationRuntimeConfigurationOwner,
)
from puripuly_heart.core.orchestrator.context import ContextResolver
from puripuly_heart.core.orchestrator.translation_diagnostics import TranslationLatencyDiagnosticsOwner
from puripuly_heart.core.orchestrator.translation_output_projection import (
    TranslationOutputProjectionOwner,
    TranslationUiMessageQueue,
)
from puripuly_heart.core.orchestrator.translation_request import (
    TranslationProcessRequest,
    TranslationRequestOwner,
)
from puripuly_heart.core.overlay.sink import OverlayApplicationReceipt, TranslationStreamUpdate
from puripuly_heart.core.runtime.output import OutputRuntime
from puripuly_heart.core.runtime.provider_handle import ProviderRuntimeHandle
from puripuly_heart.core.translation_backend import LlmTranslationBackend
from puripuly_heart.domain.models import Translation
from puripuly_heart.providers.llm.local_openai import (
    HttpxLocalOpenAIClient,
    LocalOpenAICompatibleLLMProvider,
)

ARMS = ("early", "closed", "peer0", "peer300")
EXTRA_BODY = {"reasoning_effort": "none", "temperature": 0.6, "cache_prompt": False}
START_LEAD_MS = 100
_SCREEN_IDLE_S = 0.1
HANGUL = re.compile(r"[가-힣\u1100-\u11ff\u3130-\u318f]")
_active_request = ContextVar("draft_receiver_active_request", default=None)


def emit(**row):
    print(json.dumps(row, ensure_ascii=True), flush=True)


def ms(delta_ns):
    return round(delta_ns / 1e6, 3)


def words(text):
    return re.findall(r"\w+(?:'\w+)?", text.casefold().replace("’", "'"))


def sha256(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def loopback_url(value):
    url = urlsplit(value)
    if (url.scheme != "http" or url.hostname != "127.0.0.1" or not url.port
            or url.netloc != f"127.0.0.1:{url.port}" or url.path != "/v1"
            or url.query or url.fragment):
        raise argparse.ArgumentTypeError("use an explicit owned http://127.0.0.1:PORT/v1 endpoint")
    return value


class ObservedLocalClient(HttpxLocalOpenAIClient):
    def _build_http_client(self):
        client = super()._build_http_client()
        client.event_hooks["request"].append(self._request)
        client.event_hooks["response"].append(self._response)
        return client

    @staticmethod
    async def _request(request):
        trial, item, job = _active_request.get()
        body = json.loads(request.content)
        trial.record("wire_start", item.id, request_id=job.id, rev=job.rev,
                     body_sha256=hashlib.sha256(request.content).hexdigest(),
                     model=body["model"], cache_prompt=body["cache_prompt"])

    @staticmethod
    async def _response(response):
        trial, item, job = _active_request.get()
        stamp = perf_counter_ns()
        await response.aread()
        try:
            data = response.json()
        except ValueError:
            data = {}
        if not isinstance(data, dict):
            data = {}
        trial.record("wire_end", item.id, stamp=stamp, body_read_ns=perf_counter_ns(),
                     request_id=job.id, rev=job.rev, status=response.status_code,
                     model=data.get("model"), usage=data.get("usage"), timings=data.get("timings"),
                     choices_finish=[choice.get("finish_reason") for choice in data.get("choices", [])
                                     if isinstance(choice, dict)] if isinstance(data.get("choices"), list) else [])


@dataclass
class Job:
    id: str
    output_rev: int
    rev: int
    text: str


@dataclass
class Unit:
    id: str
    order: int
    uuid: UUID = field(default_factory=uuid4)
    rev: int = -1
    text: str = ""
    head: Job | None = None
    close: dict | None = None
    publications: list[dict] = field(default_factory=list)
    stable: dict | None = None


class Trial:
    def __init__(self, trial_id, round_number, case, arm, backend, screen):
        self.id, self.round, self.case, self.arm = trial_id, round_number, case, arm
        self.screen = screen
        self.clock = SystemClock()
        self.events, self.units, self.by_uuid = [], {}, {}
        self.pending_output = {}
        self.show_ids = set()
        self.retired_peer_generation = 0
        self.endpoint = OutputRuntime(chatbox=None, clock=self.clock, overlay_sink=self,
                                      routing_observer=self.observe_routing, activation_notice_enabled=False)
        self.endpoint.activate_peer_generation(1)
        config = TranslationRuntimeConfigurationOwner(TranslationRuntimeConfig(
            source_language="en", target_language="ko", peer_translation_enabled=True,
            system_prompt=get_default_prompt(),
        ))
        diagnostics = TranslationLatencyDiagnosticsOwner(clock=self.clock, config_snapshot=config.snapshot)
        self.output = TranslationOutputProjectionOwner(
            output_runtime=self.endpoint, ui_messages=TranslationUiMessageQueue(asyncio.Queue(), self.endpoint),
            diagnostics=diagnostics, clock=self.clock,
        )
        self.requests = TranslationRequestOwner(
            config_snapshot=config.snapshot, self_runtime=ChannelRuntime(channel="self"),
            peer_runtime=ChannelRuntime(channel="peer"), context_resolver=ContextResolver(clock=self.clock),
            provider_runtime=ProviderRuntimeHandle(name="draft_receiver", provider=backend),
            diagnostics=diagnostics, presentation=self.output, clock=self.clock,
        )
        self.config = config.snapshot()
        self.jobs = 0

    def record(self, kind, unit_id, *, stamp=None, **values):
        stamp = perf_counter_ns() if stamp is None else stamp
        row = dict(kind=kind, at_ns=stamp, at_ms=ms(stamp - self.end_ns), id=unit_id, **values)
        self.events.append(row)
        return row

    def observe_routing(self, decision):
        if decision.route == "subtitle_overlay" and decision.decision != "published":
            self.record("output_rejection", None, reason=decision.reason,
                        publication_id=decision.publication_id, metadata=dict(decision.metadata))

    async def register_peer_caption(self, event, *, publication_generation, is_current=None,
                                    on_wait=None, admission_started_at=None):
        current = (publication_generation > self.retired_peer_generation
                   and (is_current is None or is_current()))
        if current:
            current = await self.emit(event)
        return OverlayApplicationReceipt(
            stage="application_accepted", outcome="applied" if current else "stale",
            publication_id=event.event_id, scene_revision=None,
        )

    def retire_peer_generation(self, generation):
        self.retired_peer_generation = max(generation, self.retired_peer_generation)

    def refresh_peer_caption_currentness(self):
        self.record("disposition", None, outcome="preview_currentness_refreshed")

    def receive(self, packet, tasks):
        unit_id, rev, text, final = (packet[k] for k in ("id", "rev", "text", "final"))
        now = perf_counter_ns()
        unit = self.units.get(unit_id)
        if unit is None:
            unit = self.units[unit_id] = Unit(unit_id, len(self.units) + 1)
            self.by_uuid[unit.uuid] = unit
            if not self.endpoint.register_peer_caption_identity(unit.uuid, 1, unit.order):
                raise RuntimeError("could not register independent Peer identity")
        previous = unit.publications[-1] if unit.publications else None
        if rev < unit.rev:
            action = "older_revision"
        elif rev == unit.rev and text != unit.text:
            action = "revision_conflict"
        elif unit.close is not None:
            action = "duplicate_after_close" if text == unit.text and final else "ignored_after_close"
        elif not text.strip() or (self.arm != "early" and not final):
            action = "ineligible"
        elif text != unit.text:
            action = "start"
        elif final:
            action = "unchanged_close"
        else:
            action = "duplicate_text"
        source = self.record("source", unit_id, stamp=now, rev=rev, text=text, final=final,
                             scheduled_ms=packet["at_ms"], lag_ms=round(ms(now - self.end_ns) - packet["at_ms"], 3),
                             action=action, retained_event_id=previous["event_id"] if previous else None,
                             retained_stale=bool(previous and previous["source_text"] != text and action == "start"),
                             provenance={k: v for k, v in packet.items()
                                         if k not in {"at_ms", "id", "rev", "text", "final"}})
        if action not in {"start", "unchanged_close", "duplicate_text"}:
            return
        unit.rev, unit.text = rev, text
        if final:
            unit.close = source
        if action == "start":
            self.jobs += 1
            job = unit.head = Job(f"{self.id}/mt/{self.jobs}", self.jobs if self.arm == "early" else 0, rev, text)
            tasks.create_task(self.translate(unit, job))
        elif final:
            self.maybe_stable(unit)

    async def translate(self, unit, job):
        if self.arm != "early":
            admitted = await self.endpoint.admit_translation_parent(
                parent_id=str(unit.uuid), channel="peer", origin="peer",
                turn_generation=1, turn_order=unit.order, retained_payloads=(job.text,),
                destination_targets={"overlay": frozenset({0})},
            )
            if "overlay" not in admitted:
                raise RuntimeError("could not admit final Peer translation parent")
        request = TranslationProcessRequest(
            parent_utterance_id=unit.uuid, utterance_id=unit.uuid, sequence=0,
            text=job.text, channel="peer", source="Peer", target_language="ko",
            context_policy="integrated_preferred", config_snapshot=self.config,
            detected_language="en", publication_generation=1, source_order=unit.order,
            turn_kind="peer", request_id=job.id,
            turn_generation=1 if self.arm != "early" else None,
            turn_order=unit.order if self.arm != "early" else None,
        )
        prepared = self.requests.prepare(job.text, channel="peer", detected_language="en",
                                         target_language="ko", peer_context_texts=())
        start = self.record("mt_start", unit.id, request_id=job.id, rev=job.rev, text=job.text,
                            context_texts=prepared.context_texts, system_prompt_sha256=sha256(prepared.system_prompt))
        token = _active_request.set((self, unit, job))
        try:
            result = await self.requests.process(request, prepared=prepared)
        finally:
            _active_request.reset(token)
        submission = result.output
        translation = submission.translation if submission is not None else None
        is_current = unit.head is job
        now = perf_counter_ns()
        outcome = ("stale_completion" if not is_current else "failed" if translation is None
                   else "selected")
        self.record("mt_end", unit.id, stamp=now, request_id=job.id, rev=job.rev,
                    source_text=job.text, text=translation.text if translation else None,
                    outcome=outcome, provider_outcome=result.outcome,
                    failure_code=submission.failure_code if submission is not None else None,
                    duration_ms=ms(now - start["at_ns"]))
        if not is_current or submission is None:
            return
        if translation is None:
            if self.arm != "early":
                await self.output.project_peer_overlay(submission)
            return
        if not HANGUL.search(translation.text):
            self.record("disposition", unit.id, request_id=job.id, rev=job.rev,
                        outcome="output_without_hangul", text=translation.text)
        self.pending_output[unit.uuid, job.output_rev] = job
        open_source = unit.close is None
        if self.arm == "early":
            submission = replace(submission, peer_caption_revision=job.output_rev,
                                 peer_request_kind="preview" if open_source else "final")
        await self.output.project_peer_overlay(
            submission, peer_preview_is_current=(lambda: unit.head is job) if open_source else None,
        )

    async def emit(self, event):
        if not isinstance(event, TranslationStreamUpdate) or not event.text.strip():
            return True
        unit = self.by_uuid[event.utterance_id]
        job = self.pending_output.pop((unit.uuid, event.peer_caption_revision))
        if unit.head is not job:
            self.record("disposition", unit.id, request_id=job.id, rev=job.rev, outcome="stale_at_sink")
            return False
        previous = unit.publications[-1] if unit.publications else None
        event_id = f"{self.id}/{event.event_id}"
        text_changed = previous is None or previous["text"] != event.text
        shown_id = event_id if text_changed else previous["display_event_id"]
        row = self.record("publication", unit.id, rev=unit.rev, request_rev=job.rev, request_id=job.id,
                          event_id=event_id, display_event_id=shown_id, overlay_event=event.type,
                          caption_id=str(unit.uuid), text=event.text, source_text=event.source_text,
                          first=previous is None, text_changed=text_changed, korean=bool(HANGUL.search(event.text)),
                          final=unit.close is not None)
        unit.publications.append(row)
        if self.screen is not None and text_changed:
            self.show_ids.add(str(unit.uuid))
            self.screen.show(str(unit.uuid), event.text, event_id=shown_id)
        self.maybe_stable(unit)
        return True

    def maybe_stable(self, unit):
        if unit.stable is not None or unit.close is None or not unit.publications:
            return
        last = unit.publications[-1]
        if last["request_id"] != unit.head.id or not last["korean"]:
            return
        unit.stable = self.record("stable", unit.id, rev=unit.rev, text=unit.text, request_id=unit.head.id,
                                  event_id=last["event_id"], display_event_id=last["display_event_id"],
                                  publication_at_ns=last["at_ns"], source_close_ns=unit.close["at_ns"])

    async def run(self, packets):
        ordered = sorted(packets, key=lambda p: p["at_ms"])
        first_offset = min(0, ordered[0]["at_ms"]) if ordered else 0
        self.start_ns = perf_counter_ns()
        self.end_ns = self.start_ns + round((START_LEAD_MS - first_offset) * 1e6)
        try:
            async with asyncio.TaskGroup() as tasks:
                for packet in ordered:
                    due = self.end_ns + round(packet["at_ms"] * 1e6)
                    await asyncio.sleep(max(0, (due - perf_counter_ns()) / 1e9))
                    self.receive(packet, tasks)
            await self.endpoint.wait_for_peer_output_idle()
        finally:
            await self.endpoint.close()
        for (utterance, _revision), job in self.pending_output.items():
            unit = self.by_uuid[utterance]
            self.record("disposition", unit.id, request_id=job.id, rev=job.rev,
                        outcome="not_delivered" if unit.head is job else "stale_before_sink")
        self.done_ns = perf_counter_ns()
        return self.summarize()

    def summarize(self):
        sources = [e for e in self.events if e["kind"] == "source"]
        terminals = [e for e in self.events if e["kind"] == "mt_end"]
        units = []
        for unit in self.units.values():
            accepted = [e for e in sources if e["id"] == unit.id
                        and e["action"] in {"start", "unchanged_close", "duplicate_text"}]
            last_run_start = next((e for e in reversed(accepted) if e["action"] == "start"), None)
            first_final_text = next((e for e in accepted if e["text"] == unit.text), None)
            first = next((e for e in unit.publications if e["korean"]), None)
            observed = unit.publications[-1] if unit.stable is not None else None
            endings = [e for e in terminals if e["id"] == unit.id]
            units.append(dict(
                id=unit.id, caption_id=str(unit.uuid), source_order=unit.order,
                committed_text=unit.text if unit.close is not None else None,
                first_publication_ms=first["at_ms"] if first else None,
                first_publication_ns=first["at_ns"] if first else None,
                first_event_id=first["display_event_id"] if first else None,
                final_source_first_seen_ms=first_final_text["at_ms"] if unit.close and first_final_text else None,
                final_source_current_since_ms=last_run_start["at_ms"] if unit.close and last_run_start else None,
                source_close_ms=unit.close["at_ms"] if unit.close else None,
                final_text_publication_ms=observed["at_ms"] if observed else None,
                final_text_event_id=observed["display_event_id"] if observed else None,
                final_translation=observed["text"] if observed else None,
                known_final_ms=unit.stable["at_ms"] if unit.stable else None,
                requests=len(endings), failures=sum(e["provider_outcome"] != "translated" for e in endings),
                stale_results=sum(e["outcome"] == "stale_completion" for e in endings),
                replacements=sum(not e["first"] and e["text_changed"] for e in unit.publications),
                idempotent_text_publications=sum(not e["text_changed"] for e in unit.publications),
                reordered_sources=sum(e["action"] == "older_revision" for e in sources if e["id"] == unit.id),
                retained_stale=sum(e["retained_stale"] for e in sources if e["id"] == unit.id),
            ))
        committed = [u for u in units if u["committed_text"] is not None]
        complete = bool(units) and all(u["known_final_ms"] is not None for u in units)
        firsts = [u for u in units if u["first_publication_ns"] is not None]
        aggregate = " ".join(u["committed_text"] for u in committed)
        source_tokens, reference_tokens = words(aggregate), words(self.case["reference"])
        matches = sum(block.size for block in SequenceMatcher(None, reference_tokens, source_tokens,
                                                               autojunk=False).get_matching_blocks())
        translated = [u for u in units if u["final_translation"] is not None]
        reference_exact = bool(reference_tokens) and source_tokens == reference_tokens
        clip = dict(
            committed_ids=[u["id"] for u in committed], translated_ids=[u["id"] for u in translated],
            missing_ids=[u["id"] for u in units if u["known_final_ms"] is None],
            first_publication_ms=min((u["first_publication_ms"] for u in firsts), default=None),
            all_sources_closed_ms=max((u["source_close_ms"] for u in committed), default=None)
            if committed and len(committed) == len(units) else None,
            all_final_source_text_first_seen_ms=max(u["final_source_first_seen_ms"] for u in committed)
            if committed and len(committed) == len(units) else None,
            final_text_publication_ms=max(u["final_text_publication_ms"] for u in units) if complete else None,
            known_complete_ms=max(u["known_final_ms"] for u in units) if complete else None,
            reference_exact_complete_ms=max(u["known_final_ms"] for u in units)
            if complete and reference_exact else None,
            committed_source_text=aggregate, reference_token_count=len(reference_tokens),
            source_token_count=len(source_tokens), reference_tokens_matched=matches,
            committed_reference_exact=reference_exact,
            committed_reference_prefix=0 < len(source_tokens) < len(reference_tokens)
            and source_tokens == reference_tokens[:len(source_tokens)],
            translated_source_text=" ".join(u["committed_text"] for u in translated),
            committed_complete=complete, empty=not units,
            first_publication_reordered=[u["id"] for u in firsts]
            != [u["id"] for u in sorted(firsts, key=lambda u: u["first_publication_ns"])],
            mt_starts=sum(e["kind"] == "mt_start" for e in self.events),
            wire_starts=sum(e["kind"] == "wire_start" for e in self.events),
            failures=sum(u["failures"] for u in units), replacements=sum(u["replacements"] for u in units),
            wall_ms=ms(self.done_ns - self.start_ns),
        )
        return dict(kind="trial", trial=self.id, round=self.round, case=self.case["id"], arm=self.arm,
                    acoustic_end_ns=self.end_ns, start_ns=self.start_ns, done_ns=self.done_ns,
                    reference=self.case["reference"], events=self.events, units=units, clip=clip)

    async def reset_screen(self, hold_ms):
        if self.screen is not None:
            await asyncio.sleep(hold_ms / 1000)
            for caption_id in sorted(self.show_ids):
                self.screen.show(caption_id, "")
            await asyncio.sleep(_SCREEN_IDLE_S)


def packet(at_ms, id, rev, text, final):
    return dict(at_ms=at_ms, id=id, rev=rev, text=text, final=final)


class ControlledCompletion:
    async def translate(self, *, utterance_id, text, **_):
        delay, korean = {
            "First line.": (0.02, "첫 문장입니다."), "First line revised.": (0.02, "첫 문장을 수정했습니다."),
            "Second line.": (0.27, "두 번째 문장입니다."), "Second line revised.": (0.02, "두 번째 문장을 수정했습니다."),
            "Third line.": (0.15, "세 번째 문장입니다."),
        }[text]
        await asyncio.sleep(delay)
        return Translation(utterance_id, korean, source_text=text, source_language="en", target_language="ko")


async def controlled(screen, hold_ms):
    case = dict(id="controlled", reference="First line revised. Second line revised. Third line.")
    backend = LlmTranslationBackend(ControlledCompletion())
    trial = Trial("controlled/early", None, case, "early", backend, screen)
    row = await trial.run([
        packet(-250, "a", 1, "First line.", False),
        packet(-100, "a", 2, "First line revised.", False),
        packet(0, "a", 3, "First line revised.", True),
        packet(10, "b", 1, "Second line.", False),
        packet(80, "b", 2, "Second line revised.", True),
        packet(110, "b", 1, "Second line.", False),
        packet(120, "c", 1, "Third line.", False),
        packet(145, "c", 2, "Third line.", True),
        packet(160, "c", 2, "Third line.", True),
    ])
    row["kind"] = "controlled_trial"
    emit(**row)
    a, b, c = row["units"]
    assert a["requests"] == 2 and a["replacements"] == 1 and a["retained_stale"] == 1
    assert a["final_text_publication_ms"] < a["source_close_ms"] <= a["known_final_ms"]
    assert b["requests"] == 2 and b["stale_results"] == 1 and b["reordered_sources"] == 1
    assert b["replacements"] == 0 and b["final_translation"] == "두 번째 문장을 수정했습니다."
    assert c["requests"] == 1 and c["source_close_ms"] < c["final_text_publication_ms"]
    assert row["clip"]["committed_complete"] and row["clip"]["mt_starts"] == 5
    await trial.reset_screen(hold_ms)
    peer = Trial("controlled/peer", None, case, "peer0", backend, screen)
    row = await peer.run([
        packet(10, "p1", 1, "Second line.", True),
        packet(60, "p2", 1, "Third line.", True),
    ])
    row["kind"] = "controlled_trial"
    emit(**row)
    assert row["clip"]["committed_complete"] and row["clip"]["mt_starts"] == 2
    assert row["clip"]["first_publication_reordered"] and row["clip"]["replacements"] == 0
    assert row["clip"]["first_publication_ms"] < row["clip"]["known_complete_ms"]
    await peer.reset_screen(hold_ms)
    emit(kind="controlled_check", outcome="passed", mt_starts=7)


async def measured(args, screen, stack):
    trace_bytes = args.trace.read_bytes()
    cases = json.loads(trace_bytes)["cases"]
    if args.case:
        cases = [case for case in cases if case["id"] in args.case]
    if not cases:
        raise ValueError("no selected trace cases")
    client = ObservedLocalClient(base_url=args.base_url, model=args.model, extra_body=EXTRA_BODY)
    provider = LocalOpenAICompatibleLLMProvider(client=client)
    stack.push_async_callback(provider.close)
    backend = LlmTranslationBackend(provider)
    emit(kind="setup", trace_sha256=hashlib.sha256(trace_bytes).hexdigest(), rounds=args.rounds,
         cases=[c["id"] for c in cases], model=args.model, base_url=args.base_url,
         import_file=sys.modules["puripuly_heart"].__file__, python=sys.version,
         options=EXTRA_BODY, source_language="en", target_language="ko", history="frozen empty",
         screen_attached=screen is not None, screen_hold_ms=args.screen_hold_ms if screen is not None else None,
         boundary="Paced trace receipt to production Peer overlay-delivery sink; optional separate desktop observations. "
                  "Existing Peer final events are replayed at the measured consumer times, independent source IDs, "
                  "production request preparation/process and Peer overlay output, not ASR or full turn-life cycle. "
                  "The owned sink accepts independently delivered units without production presenter pacing/expiry. "
                  "Direct result selection, timing of commitment and display retention are benchmark-only. "
                  "One provider across arms; rounds serial with alternating arm orders. Obsolete calls settle, not cancel.")
    warmup = dict(id="model-warmup", reference="The blue notebook is on the desk.")
    trial = Trial("model-warmup", None, warmup, "closed", backend, None)
    row = await trial.run([packet(0, "warmup", 1, warmup["reference"], True)])
    row["kind"] = "warmup"
    emit(**row)
    if not row["clip"]["committed_complete"]:
        raise RuntimeError("real model warm-up produced no publishable Korean result")
    order = (0, 1, 3, 2)
    for repeat in range(args.rounds):
        for case_index, case in enumerate(cases):
            rotation = (repeat + case_index) % len(ARMS)
            for position, index in enumerate(order, 1):
                arm = ARMS[(index + rotation) % len(ARMS)]
                trial = Trial(f"{repeat + 1}/{case_index + 1}/{arm}", repeat + 1, case, arm, backend, screen)
                row = await trial.run(case["arms"][arm])
                emit(**row, arm_position=position)
                await trial.reset_screen(args.screen_hold_ms)


async def main(args):
    screen = None
    try:
        async with AsyncExitStack() as stack:
            if args.screen:
                from benchmarks.p2p.draft_screen import DraftScreen

                screen = await stack.enter_async_context(DraftScreen())
            if args.controlled:
                await controlled(screen, args.screen_hold_ms)
            else:
                await measured(args, screen, stack)
    finally:
        if screen is not None:
            for observation in screen.observations:
                emit(kind="screen", observation=observation)
            emit(kind="screen_lifecycle", renderer_exit_code=screen.renderer_exit_code,
                 renderer_shutdown_complete=screen.renderer_shutdown_complete)


def parse_args():
    parser = argparse.ArgumentParser(description="Paced #497 draft receipt through real local Peer MT and output")
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--case", action="append", help="limit to named cases (repeatable)")
    parser.add_argument("--base-url", type=loopback_url)
    parser.add_argument("--model")
    parser.add_argument("--rounds", type=int, choices=(1, 2, 3, 4), default=4)
    parser.add_argument("--screen", action="store_true")
    parser.add_argument("--screen-hold-ms", type=int, default=400)
    parser.add_argument("--controlled", action="store_true", help="separate timed routing invariant control, no model")
    args = parser.parse_args()
    if not args.controlled and not (args.trace and args.base_url and args.model):
        parser.error("real measurement requires --trace, --base-url and --model")
    return args


if __name__ == "__main__":
    asyncio.run(main(parse_args()))
