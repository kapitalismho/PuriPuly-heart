from __future__ import annotations

import heapq
import json
from collections import Counter
from dataclasses import asdict, dataclass, fields, replace
from typing import Literal, NamedTuple

from . import activation


WAIT_MS = 120
PROJECTION_MS = 10
CUTOVER_END_MS = 7500
POLICIES = ("existing_peer", "original_only", "ready_only", "bounded_wait", "race")
Route = Literal["legacy", "direct"]

REUSED_CASES = {
    "pr472-n1": "I'm heading back now. I'll join you later.",
    "dev-address-1": "Could we stick to usted for the tour, please?",
    "dev-address-2": "Would you mind waiting by the north gate?",
    "decision-caption-1": "문이 열리면,",
    "decision-caption-continuation": "왼쪽 버튼부터 눌러 주세요.",
}


class Scope(NamedTuple):
    session: str
    generation: int
    route: Route


class Identity(NamedTuple):
    session: str
    sender: str
    run: str
    utterance: str


@dataclass(frozen=True)
class Profile:
    source: str
    target: str
    model: str
    prompt: str
    context: tuple[str, ...]
    speaker: str
    style: str
    options: tuple[tuple[str, str], ...]

PLAIN_FINAL = Profile("en", "es", "fixed-model@revision", "peer-final-v1", (),
                      "no-model-visible-speaker", "plain", (("temperature", "0"),))
WITH_REGISTER = replace(PLAIN_FINAL, context=(REUSED_CASES["dev-address-1"],))
SELF_DIFFERENT = replace(
    WITH_REGISTER, prompt="self-normal-v1", style="formal", speaker="self-model-binding",
    context=(*WITH_REGISTER.context, "Sender-only context not seen by the receiver."),
    options=(("temperature", "0.2"),),
)
PARTICIPANTS = {"bob": "B", "alice": "C"}
BOUNDARIES = ("translation_input", "receiver_mt", "translation_result", "caption", "new_context")


@dataclass(frozen=True)
class Source:
    scope: Scope
    identity: Identity
    revision: int
    text: str
    profile: Profile


@dataclass(frozen=True)
class Provisional:
    available_ms: int
    text: str
    profile: Profile


@dataclass(frozen=True)
class SelfMT:
    start_ms: int
    service_ms: int
    wire_ms: int = 60
    failed: bool = False
    profile: Profile | None = None
    provisional: Provisional | None = None


@dataclass(frozen=True)
class Revision:
    commit_ms: int
    wire_ms: int | None
    self_mt: SelfMT | None = None
    original_duplicates_at: tuple[int, ...] = ()
    derived_duplicates_at: tuple[int, ...] = ()
    identity_probes: bool = False
    profile_probes: bool = False


@dataclass(frozen=True)
class Unit:
    label: str
    speaker: str
    utterance: str
    start_ms: int
    end_ms: int
    legacy_final_ms: int
    peer_mt_ms: int
    revisions: tuple[Revision, ...]
    case: str = "dev-address-2"
    peer_fails: bool = False


UNITS = (
    Unit("startup", "alice", "startup", 150, 430, 940, 300, (Revision(635, 60),), "dev-address-1"),
    Unit("join_edge", "alice", "join", 900, 1130, 1640, 300, (Revision(1320, 60),)),
    Unit("same_alice", "alice", "same", 1060, 1310, 1810, 340,
         (Revision(1510, 70, SelfMT(1450, 90, provisional=Provisional(1450, REUSED_CASES["pr472-n1"], PLAIN_FINAL)),
                   derived_duplicates_at=(4140,), identity_probes=True),),
         "pr472-n1"),
    Unit("same_bob", "bob", "same", 1140, 1380, 1880, 340,
         (Revision(1570, 110, SelfMT(1450, 100, 40,
                   provisional=Provisional(1440, REUSED_CASES["pr472-n1"], PLAIN_FINAL))),), "pr472-n1"),
    Unit("late", "alice", "late", 1480, 1750, 2250, 350,
         (Revision(1950, 60, SelfMT(1950, 230)),)),
    Unit("repair", "bob", "repair", 1860, 2110, 2610, 340,
         (Revision(2300, 50, SelfMT(2300, 130), original_duplicates_at=(2500,)),
          Revision(2400, 45, SelfMT(2400, 80, 40), original_duplicates_at=(2540,)))),
    Unit("missing_self_mt", "bob", "missing", 2170, 2460, 2960, 320, (Revision(2660, 60),)),
    Unit("failed_self_and_peer_mt", "alice", "failed", 2480, 2670, 3170, 320,
         (Revision(2870, 50, SelfMT(2780, 160, failed=True,
                   provisional=Provisional(2770, REUSED_CASES["dev-address-2"], WITH_REGISTER))),),
         peer_fails=True),
    Unit("incompatible", "bob", "incompatible", 2740, 2940, 3440, 350,
         (Revision(3140, 80, SelfMT(3090, 90, profile=SELF_DIFFERENT,
                   provisional=Provisional(3080, REUSED_CASES["dev-address-2"], SELF_DIFFERENT)),
                   profile_probes=True),)),
    Unit("lost_original", "bob", "lost", 2980, 3160, 3670, 320,
         (Revision(3350, None, SelfMT(3350, 110)),)),
    Unit("rollback_result", "alice", "rollback_result", 3400, 3750, 4250, 320,
         (Revision(3920, 70, SelfMT(3920, 180)),)),
    Unit("rollback_edge", "bob", "rollback_edge", 3840, 4150, 4650, 330, (Revision(4350, 60),)),
    Unit("fallback", "alice", "fallback", 4100, 4360, 4860, 320, (Revision(4550, 60),)),
    Unit("legacy_inflight", "bob", "legacy_inflight", 4680, 5020, 5470, 320, (Revision(5200, 60),)),
    Unit("resumed_direct", "alice", "resumed", 5540, 5770, 6270, 340,
         (Revision(5960, 50, SelfMT(5830, 160, provisional=Provisional(
             5820, REUSED_CASES["dev-address-2"], WITH_REGISTER))),)),
    Unit("room_result", "bob", "room_result", 6340, 6580, 7080, 130,
         (Revision(6760, 100, SelfMT(6760, 170, 115)),)),
    Unit("room_edge", "alice", "room_edge", 6910, 7060, 7340, 140, (Revision(7240, 60),)),
    Unit("new_room", "bob", "same", 7050, 7120, 7300, 160, (Revision(7230, 30, SelfMT(7230, 70)),)),
)


class Event(NamedTuple):
    time_ms: int
    priority: int
    sequence: int
    kind: str
    label: str
    source: Source
    derived: Source | None


PRIORITY = {
    "original": 0, "legacy_final": 0, "commit": 1, "self_start": 2, "self_done": 3,
    "self_offer": 4, "derived": 5, "peer_done": 6, "deadline": 7, "projection": 8,
}


def _scope_at(trace: list[tuple[int, str, int, Route]], time_ms: int) -> Scope:
    return Scope(*next(row[1:] for row in reversed(trace) if row[0] <= time_ms))


def _profile(unit: Unit, session: str) -> Profile:
    if unit.case == "dev-address-2" and unit.start_ms >= UNITS[0].legacy_final_ms and session == "room1":
        return WITH_REGISTER
    return PLAIN_FINAL


def _mismatches(expected: Source, offered: Source) -> list[str]:
    differences = [name for name in Identity._fields
                   if getattr(expected.identity, name) != getattr(offered.identity, name)]
    differences.extend(name for name in ("revision", "text")
                       if getattr(expected, name) != getattr(offered, name))
    differences.extend(field.name for field in fields(Profile)
                       if getattr(expected.profile, field.name) != getattr(offered.profile, field.name))
    return differences


def _replay(
    trace: list[tuple[int, str, int, Route]],
    policy: str,
    workload: tuple[Unit, ...] = UNITS,
    *,
    sender_trace: list[tuple[int, str, int, Route]] | None = None,
    transition: str = "pinned",
) -> dict:
    units = {unit.label: unit for unit in workload}
    sender_trace = trace if sender_trace is None else sender_trace
    queue: list[Event] = []
    sequence = 0
    audit: list[dict] = []
    attempts: list[dict] = []
    current_scopes = {unit.label: _scope_at(trace, unit.start_ms) for unit in workload}
    send_scopes = {unit.label: _scope_at(sender_trace, unit.start_ms) for unit in workload}
    samples = {
        unit.label: {
            "fixture": unit.case,
            "speech_start_ms": unit.start_ms,
            "source_end_ms": unit.end_ms,
            "capture_scope": current_scopes[unit.label]._asdict(),
            "crossed_cutover": current_scopes[unit.label] != _scope_at(trace, unit.end_ms),
            "sender_capture_scope": send_scopes[unit.label]._asdict(),
            "sender_crossed_cutover": send_scopes[unit.label] != _scope_at(sender_trace, unit.end_ms),
            "self_commit_ms": unit.revisions[-1].commit_ms,
            "final_source_revision": 1 if current_scopes[unit.label].route == "legacy" else len(unit.revisions),
            "self_commits": [], "dispatches": [], "p2p_receipts": [], "derived_receipts": [],
            "legacy_candidate_ms": unit.legacy_final_ms,
            "receiver_mt_complete_ms": [], "first_readable_ms": None,
            "first_readable_kind": None, "final_translated_ms": None, "selected_from": None,
            "selected_mt_complete_ms": None,
            "stale_output_rejections": 0,
        } for unit in workload
    }
    committed_self: dict[Identity, Source] = {}
    admitted: dict[tuple[Scope, Identity], Source] = {}
    context_rows: dict[tuple[Scope, Identity], Source] = {}
    cached: dict[tuple[Scope, Identity, int], list[Source]] = {}
    started: set[Source] = set()
    selected: dict[Source, tuple[str, int]] = {}

    def schedule(kind: str, when: int, label: str, source: Source, derived: Source | None = None):
        nonlocal sequence
        sequence += 1
        heapq.heappush(queue, Event(when, PRIORITY[kind], sequence, kind, label, source, derived))

    def observed_scope(event: Event, boundary: str) -> Scope:
        view = sender_trace if boundary.startswith("outbound_") else trace
        return _scope_at(view, event.time_ms)

    def observe(event: Event, boundary: str, status: str, **details):
        stamp = event.source.scope
        audit.append({
            "at_ms": event.time_ms, "unit": event.label, "boundary": boundary,
            "status": status, "scope": stamp._asdict(),
            "current": observed_scope(event, boundary)._asdict(),
            "identity": event.source.identity._asdict(), "revision": event.source.revision,
            "attribution": event.source.identity.sender if stamp.route == "direct" else "Peer (unattributed)",
            **details,
        })

    def handed_off(event: Event, boundary: str, active: Scope) -> bool:
        if transition == "pinned" or boundary.startswith("outbound_"):
            return False
        source = event.source
        if source.scope.session != active.session:
            return False
        capture = current_scopes[event.label]
        if source.scope == capture:
            return True
        return (transition == "drain_shadow" and samples[event.label]["crossed_cutover"]
                and capture.route == "direct" and source.scope == capture._replace(route="legacy"))

    def authorized(event: Event, boundary: str, *, check_revision: bool = False) -> bool:
        source = event.source
        active = observed_scope(event, boundary)
        status = None
        if source.scope != active and handed_off(event, boundary, active):
            if check_revision and admitted.get((source.scope, source.identity)) != source:
                observe(event, boundary, "stale_revision")
                return False
            observe(event, boundary, "handed_off")
            return True
        if source.scope.session != active.session:
            status = "stale_session"
        elif source.scope.generation != active.generation:
            status = "stale_generation"
        elif source.scope.route != active.route:
            status = "wrong_route"
        elif check_revision and admitted.get((source.scope, source.identity)) != source:
            status = "stale_revision"
        if status is not None:
            observe(event, boundary, status)
            if boundary in {"caption", "translation_result"}:
                samples[event.label]["stale_output_rejections"] += 1
            return False
        return True

    def start_peer(event: Event):
        source = event.source
        if source in started or source in selected:
            return
        if not authorized(event, "receiver_mt", check_revision=True):
            return
        started.add(source)
        attempts.append({"unit": event.label, "owner": "receiver", "route": source.scope.route,
                         "revision": source.revision, "start_ms": event.time_ms,
                         "complete_ms": event.time_ms + units[event.label].peer_mt_ms,
                         "failed": units[event.label].peer_fails})
        observe(event, "receiver_mt", "accepted", profile=asdict(source.profile))
        schedule("peer_done", event.time_ms + units[event.label].peer_mt_ms, event.label, source)

    def select(event: Event, origin: str):
        source = event.source
        if source in selected:
            observe(event, "translation_result", "already_selected", result=origin)
            return
        completed_at = event.time_ms
        if origin == "self_mt":
            completed_at = next(attempt["complete_ms"] for attempt in attempts
                                if attempt["owner"] == "sender" and attempt["unit"] == event.label
                                and attempt["revision"] == source.revision)
        selected[source] = (origin, completed_at)
        observe(event, "translation_result", "accepted", result=origin)
        schedule("projection", event.time_ms + PROJECTION_MS, event.label, source)

    for unit in workload:
        stamp = send_scopes[unit.label]
        run = f"{unit.speaker}-run{'1' if stamp.session == 'room1' else '2'}"
        identity = Identity(stamp.session, unit.speaker, run, unit.utterance)
        profile = _profile(unit, stamp.session)
        text = REUSED_CASES[unit.case]
        for number, revision in enumerate(unit.revisions, 1):
            source = Source(stamp._replace(route="direct"), identity, number,
                            "Would you mind waiting by the gate?"
                            if unit.label == "repair" and number == 1 else text, profile)
            schedule("commit", revision.commit_ms, unit.label, source)
            if revision.self_mt is not None:
                mt = revision.self_mt
                provisional = mt.provisional
                if ((mt.start_ms < revision.commit_ms and provisional is None)
                        or (provisional is not None and provisional.available_ms > mt.start_ms)):
                    raise ValueError(f"Self MT starts before its source is available: {unit.label}")
                offered = replace(source, profile=mt.profile or profile)
                if provisional is not None:
                    offered = replace(offered, text=provisional.text, profile=provisional.profile)
                schedule("self_start", mt.start_ms, unit.label, source, offered)
                schedule("self_done", mt.start_ms + mt.service_ms, unit.label, source, offered)
        receiver = current_scopes[unit.label]
        legacy = Source(receiver._replace(route="legacy"),
                        Identity(receiver.session, "", "local-peer", unit.label), 1, text,
                        _profile(unit, receiver.session))
        schedule("legacy_final", unit.legacy_final_ms, unit.label, legacy)

    while queue:
        event = heapq.heappop(queue)
        now, _, _, kind, label, source, offered = event
        if now > CUTOVER_END_MS:
            raise ValueError(f"Cutover fixture exceeds its observation horizon: {event}")
        unit = units[label]
        row = samples[label]
        key = (source.scope, source.identity)
        revision = unit.revisions[source.revision - 1]
        if kind == "commit":
            committed_self[source.identity] = source
            row["self_commits"].append({"revision": source.revision, "at_ms": now, "text": source.text})
            if (send_scopes[label].route != "direct" or row["sender_crossed_cutover"]
                    or not authorized(event, "outbound_original")):
                continue
            row["dispatches"].append({"revision": source.revision, "at_ms": now})
            observe(event, "outbound_original", "accepted", origin="local_self")
            if revision.wire_ms is not None:
                schedule("original", now + revision.wire_ms, label, source)
            for duplicate_at in revision.original_duplicates_at:
                schedule("original", duplicate_at, label, source)
            if policy == "original_only" or not (revision.identity_probes or revision.profile_probes):
                continue
            if revision.wire_ms is None:
                raise ValueError("Compatibility probe needs a canonical receipt")
            probe_at = now + revision.wire_ms + 5
            if revision.identity_probes:
                for field in Identity._fields:
                    forged = source.identity._replace(**{field: "other"})
                    schedule("derived", probe_at, label, source, replace(source, identity=forged))
                schedule("derived", probe_at, label, source, replace(source, revision=99))
                schedule("derived", probe_at, label, source, replace(source, text="Wrong original."))
            if revision.profile_probes:
                for field, value in {
                    "source": "ja", "target": "fr", "model": "other", "prompt": "other", "context": (),
                    "speaker": "other", "style": "other", "options": (),
                }.items():
                    mutated = replace(source.profile, **{field: value})
                    schedule("derived", probe_at, label, source, replace(source, profile=mutated))
        elif kind == "self_start":
            mt = revision.self_mt
            attempts.append({
                "unit": label, "owner": "sender", "route": "self", "revision": source.revision,
                "start_ms": now, "complete_ms": now + mt.service_ms, "failed": mt.failed,
                "source_text": offered.text, "profile": asdict(offered.profile),
                "source_available_ms": (revision.commit_ms if mt.provisional is None
                                        else mt.provisional.available_ms),
                "request_origin": "committed" if mt.provisional is None else "provisional",
            })
        elif kind == "self_done":
            mt = revision.self_mt
            if (not mt.failed and policy not in {"existing_peer", "original_only"}
                    and send_scopes[label].route == "direct" and not row["sender_crossed_cutover"]):
                schedule("self_offer", max(now, revision.commit_ms), label, source, offered)
        elif kind == "self_offer":
            mt = revision.self_mt
            current = committed_self.get(source.identity)
            if current is None:
                raise ValueError(f"Self MT offer before commitment: {label}")
            if current.revision != source.revision:
                observe(event, "outbound_derived", "stale_revision",
                        current_committed_revision=current.revision)
                continue
            committed_request = replace(current, profile=mt.profile or current.profile)
            if differences := _mismatches(committed_request, offered):
                observe(event, "outbound_derived", "superseded_provisional", mismatches=differences)
                continue
            if authorized(event, "outbound_derived"):
                observe(event, "outbound_derived", "accepted")
                schedule("derived", now + mt.wire_ms, label, source, offered)
                for duplicate_at in revision.derived_duplicates_at:
                    schedule("derived", duplicate_at, label, source, offered)
        elif kind in {"original", "legacy_final"}:
            if kind == "original":
                row["p2p_receipts"].append({"revision": source.revision, "at_ms": now})
            if not authorized(event, "translation_input"):
                continue
            previous = admitted.get(key)
            if previous is not None and previous.revision >= source.revision:
                observe(event, "translation_input", "duplicate" if previous == source else "stale_revision")
                continue
            admitted[key] = source
            observe(event, "translation_input", "accepted", text=source.text)
            if authorized(event, "new_context", check_revision=True):
                operation = "replace" if key in context_rows else "append"
                context_rows[key] = source
                observe(event, "new_context", "accepted", operation=operation, text=source.text)
            if kind == "legacy_final" or policy == "original_only":
                start_peer(event)
                continue
            from_cache = cached.pop((*key, source.revision), ())
            for candidate in from_cache:
                differences = _mismatches(source, candidate)
                if differences:
                    observe(event, "derived", "incompatible", mismatches=differences)
                else:
                    observe(event, "derived", "used_from_cache")
                    select(event, "self_mt")
                    break
            if source in selected:
                continue
            if policy == "bounded_wait":
                schedule("deadline", now + WAIT_MS, label, source)
            else:
                start_peer(event)
        elif kind == "derived":
            row["derived_receipts"].append({"revision": source.revision, "at_ms": now})
            if not authorized(event, "derived"):
                continue
            previous = admitted.get(key)
            if previous is not None and previous.revision > source.revision:
                observe(event, "derived", "stale_revision")
            elif previous is None or previous.revision < source.revision:
                cached.setdefault((*key, source.revision), []).append(offered)
                observe(event, "derived", "cached_without_source")
            elif differences := _mismatches(previous, offered):
                observe(event, "derived", "incompatible", mismatches=differences)
            elif (previous in selected or policy == "ready_only"
                  or (policy == "bounded_wait" and previous in started)):
                observe(event, "derived", "too_late")
            else:
                observe(event, "derived", "used")
                select(event._replace(source=previous), "self_mt")
        elif kind == "deadline":
            start_peer(event)
        elif kind == "peer_done":
            row["receiver_mt_complete_ms"].append({"revision": source.revision, "at_ms": now})
            if authorized(event, "translation_result", check_revision=True):
                select(event, "source_only" if unit.peer_fails else "peer_mt")
        elif kind == "projection":
            if authorized(event, "caption", check_revision=True):
                origin, completed_at = selected[source]
                observe(event, "caption", "accepted", result=origin)
                if row["first_readable_ms"] is None:
                    row["first_readable_ms"] = now
                    row["first_readable_kind"] = "source_only" if origin == "source_only" else "translated"
                if source.revision != row["final_source_revision"]:
                    continue
                row["selected_from"] = origin
                row["selected_mt_complete_ms"] = completed_at
                if origin != "source_only":
                    row["final_translated_ms"] = now

    for row in samples.values():
        final_revision = row["final_source_revision"]
        if row["final_translated_ms"] is not None:
            row["missing_final_reason"] = None
        elif row["crossed_cutover"]:
            row["missing_final_reason"] = "cutover_whole_unit_omitted"
        elif (row["p2p_receipts"]
              and any(packet["revision"] == final_revision for packet in row["dispatches"])
              and all(packet["revision"] < final_revision for packet in row["p2p_receipts"])):
            row["missing_final_reason"] = "final_original_not_received"
        elif row["first_readable_kind"] == "source_only":
            row["missing_final_reason"] = "receiver_mt_failed_source_only"
        elif row["stale_output_rejections"]:
            row["missing_final_reason"] = "stale_inflight_output"
        elif row["dispatches"] and not row["p2p_receipts"]:
            row["missing_final_reason"] = "original_not_received"
        else:
            row["missing_final_reason"] = "authority_changed_before_admission_or_wait_expired"
    return {"samples": samples, "mt_attempts": attempts, "admission_audit": audit}


def _distribution(values: list[int], denominator: int) -> dict:
    values = sorted(values)
    count = len(values)
    return {"n": count, "missing": denominator - count, "denominator": denominator,
            "p50_ms": values[(50 * count + 99) // 100 - 1] if count else None,
            "p95_ms": values[(95 * count + 99) // 100 - 1] if count else None}


def _summary(result: dict, baseline: dict, hazards: list[dict]) -> dict:
    samples = result["samples"]
    audit = result["admission_audit"]
    attempts = result["mt_attempts"]
    baseline_samples = baseline["samples"]
    accepted = [record for record in audit if record["status"] == "accepted"]
    admitted_keys = Counter(
        (row["boundary"], tuple(row["scope"].values()), tuple(row["identity"].values()), row["revision"])
        for row in accepted if row["boundary"] in BOUNDARIES
    )
    unsafe = []
    for row in accepted:
        scope = row["scope"]
        if row["boundary"] not in BOUNDARIES or scope["route"] != "direct":
            continue
        triggered = [
            hazard["event"] for hazard in hazards
            if any(interval["session"] == scope["session"]
                   and interval["generation"] == scope["generation"]
                   and interval["start_ms"] <= row["at_ms"] < interval["end_ms"]
                   for interval in hazard["active_while_unsafe"])
        ]
        if triggered:
            unsafe.append({
                **row, "source_participant": PARTICIPANTS[row["identity"]["sender"]],
                "hazards": triggered,
            })
    clips = [row["source_end_ms"] - row["speech_start_ms"]
             for row in samples.values() if row["crossed_cutover"]]
    paired = {}
    for name, labels in {
        "all": tuple(samples),
        "direct_capture": tuple(label for label, row in samples.items()
                                if row["capture_scope"]["route"] == "direct"),
    }.items():
        paired[name] = {
            metric: _distribution([
                samples[label][metric] - baseline_samples[label][metric] for label in labels
                if samples[label][metric] is not None and baseline_samples[label][metric] is not None
            ], len(labels)) for metric in ("first_readable_ms", "final_translated_ms")
        }
    summary = {
        "mt_requests": dict(Counter(attempt["owner"] for attempt in attempts)),
        "mt_failures": dict(Counter(attempt["owner"] for attempt in attempts if attempt["failed"])),
        "mt_request_total": len(attempts),
        "admission_rejections": dict(Counter(f'{row["boundary"]}:{row["status"]}' for row in audit
                                             if row["status"] != "accepted")),
        "authority_violations": {
            name: sum(row["scope"] != row["current"] for row in accepted if row["boundary"] == name)
            for name in BOUNDARIES
        },
        "actual_unsafe_direct_admissions": {
            "counts": {name: sum(row["boundary"] == name for row in unsafe) for name in BOUNDARIES},
            "events": unsafe,
        },
        "duplicate_semantic_admissions": sum(count - 1 for count in admitted_keys.values()),
        "outbound_non_self": sum(row["origin"] != "local_self" for row in accepted
                                 if row["boundary"] == "outbound_original"),
        "cutover": {"denominator": len(samples), "omitted_whole_units": len(clips), "partial_clips": 0,
                    "omitted_source_ms": sum(clips), "max_omitted_unit_ms": max(clips, default=0)},
        "final_outcomes": dict(Counter(row["missing_final_reason"] or row["selected_from"]
                                       for row in samples.values())),
        "legacy_fallback_readable_units": [row["unit"] for row in accepted
                                           if row["boundary"] == "caption" and row["scope"]["generation"] == 2
                                           and row["scope"]["route"] == "legacy"],
        "paired_delta_vs_existing_ms": paired,
    }
    for metric in ("first_readable_ms", "final_translated_ms"):
        summary[f"from_source_end_to_{metric}"] = _distribution([
            row[metric] - row["source_end_ms"] for row in samples.values() if row[metric] is not None
        ], len(samples))
    return summary


def _cloud_preview() -> dict:
    source_end = 7500
    self_commit = 7730
    direct_receipt = 7790
    peer_final = 8060
    first_partial = 1300
    preview_start = first_partial + 5000
    mt_service = 400
    preview_mt_done = preview_start + mt_service
    full_peer_done = peer_final + mt_service
    full_direct_done = direct_receipt + mt_service
    return {
        "condition": "Separate steady-state one-unit cloud Peer overlay, eligible preview; no cutover",
        "same_committed_final": " ".join(REUSED_CASES[case] for case in
                                        ("decision-caption-1", "decision-caption-continuation")),
        "preview_prefix": REUSED_CASES["decision-caption-1"],
        "source_end_ms": source_end, "self_commit_ms": self_commit,
        "direction": "ko->en", "matched_unit_denominator": 1,
        "direct_minus_legacy_ms": {"first_readable": full_direct_done - preview_mt_done,
                                  "full_translation": full_direct_done - full_peer_done},
        "existing_peer": {
            "first_partial_ms": first_partial, "p2p_receipt_ms": None,
            "mt": [{"kind": "preview", "start_ms": preview_start, "complete_ms": preview_mt_done},
                   {"kind": "final", "start_ms": peer_final, "complete_ms": full_peer_done}],
            "first_readable_ms": preview_mt_done + PROJECTION_MS,
            "final_translated_ms": full_peer_done + PROJECTION_MS,
            "sender_mt_requests": 0, "receiver_mt_requests": 2,
        },
        "original_only": {
            "p2p_receipt_ms": direct_receipt,
            "mt": [{"kind": "final", "start_ms": direct_receipt, "complete_ms": full_direct_done}],
            "first_readable_ms": full_direct_done + PROJECTION_MS,
            "final_translated_ms": full_direct_done + PROJECTION_MS,
            "sender_mt_requests": 0, "receiver_mt_requests": 1,
        },
    }


def _asymmetric_cutover(trace: list[tuple[int, str, int, Route]]) -> dict:
    sender_trace = [row for row in trace if row[0] <= 1000]
    sender_trace.append((5750, *_scope_at(trace, 5500)))
    workload = (
        Unit("old_receiver_tag", "bob", "old-tag", 5550, 5600, 5700, 160, (Revision(5630, 60),),
             "pr472-n1"),
        Unit("fresh_receiver_tag", "bob", "fresh-tag", 5790, 5830, 5960, 160,
             (Revision(5880, 60, SelfMT(5840, 30, provisional=Provisional(
                 5830, "I'm heading back now.", PLAIN_FINAL))),), "pr472-n1"),
    )
    return {
        "condition": "B still holds A's old direct generation (1) when A resumes at generation 3. "
                     "B gets A's new generation at 5750 ms, never retags the old utterance, and "
                     "stamps fresh capture with generation 3. A admits by tag equality on arrival, "
                     "without comparing any sender timestamp with its own clock. The fresh unit's "
                     "changed provisional source also exercises charged Self work that cannot be offered.",
        "policy": "ready_only",
        "receiver_trace": trace,
        "sender_trace": sender_trace,
        **_replay(trace, "ready_only", workload, sender_trace=sender_trace),
    }


def _revision_delivery_controls(trace: list[tuple[int, str, int, Route]]) -> dict:
    repair = next(unit for unit in UNITS if unit.label == "repair")
    r1, r2 = repair.revisions
    controls = {
        "r2_original_delayed": (r1, replace(r2, wire_ms=150, original_duplicates_at=())),
        "r2_original_lost": (r1, replace(r2, wire_ms=None, original_duplicates_at=())),
        "r1_derived_in_flight": (replace(r1, self_mt=SelfMT(2300, 30, 160)), r2),
    }
    return {
        "policy": "race",
        "condition": "Withhold or delay only the receiver's canonical r2 packet so an erroneous late "
                     "r1 Self offer could win. Without r2 the receiver can finish its own r1 MT; "
                     "r2 derived alone never becomes a source. Separately, delay an r1 Self packet "
                     "that was offered while r1 was current so it arrives after r2 admission.",
        "scenarios": {name: _replay(trace, "race", (replace(repair, revisions=revisions),))
                      for name, revisions in controls.items()},
    }


def run() -> dict:
    trace = [tuple(row) for row in activation.trace() if row[0] <= CUTOVER_END_MS]
    hazards = activation.run()["scenarios"]["delivery"]["hazards"]
    baseline_trace = [(*row[:3], "legacy") for index, row in enumerate(trace)
                      if index == 0 or row[1] != trace[index - 1][1]]
    results = {policy: _replay(baseline_trace if policy == "existing_peer" else trace, policy)
               for policy in POLICIES}
    for result in results.values():
        result["summary"] = _summary(result, results["existing_peer"], hazards)
    return {
        "evidence": "Deterministic causal simulation on one synthetic clock; no renderer, actual voice, "
                    "provider, live network or model-quality observations",
        "fixture_reference": "issue-486@72e736b9:benchmarks/translation/cases.json (v1)",
        "reused_texts": REUSED_CASES,
        "fixture_rationale": "N1 for overlapping identical originals; the two address turns retain a "
                             "prior source-only register cue; the caption pair distinguishes a prefix "
                             "from its committed full utterance. Timings, packet schedule, revisions and "
                             "identities are new; no old outputs or provider timings are sampled.",
        "workload": "Receiver A; B (bob) and C (alice) speak, D is idle. Ordinary final-only Peer overlay with source-only "
                    "failure fallback; identical ASR source assumed except modeled correction/loss; "
                    "one receiver final MT service delay per matched unit, no provider queueing.",
        "participants": {"receiver": "A", "speakers": PARTICIPANTS, "idle": ["D"]},
        "hazard_accounting": "Activation's actual-unsafe intervals are half-open fixture truth applied "
                             "after replay; they never change a routing decision. authority_violations "
                             "instead counts violations of the current observed scope.",
        "activation_hazards": hazards,
        "context": "Fixed ordered source-history snapshots across policies; compatible derived profiles "
                   "are a positive-control ceiling, not asserted production equivalence. Admission "
                   "audits canonical source upserts separately; no feedback, future target history, "
                   "or preview history.",
        "output_boundary": "First nonempty modeled overlay projection (including source-only fallback), "
                           "not UI History order, renderer visibility or provider token arrival. "
                           "Final time needs a successful full translation; production Peer overlay can "
                           "project before ordered settlement. A positive source-end-to-projection "
                           "delay is not a before-heard-voice measurement.",
        "transition_policy": "In the matched table the sender mirrors the receiver's observed epoch "
                             "at capture; the asymmetric control removes that assumption. Capture "
                             "pins room/generation/route; omit whole units spanning a cutoff, drop "
                             "in-flight outputs after authority changes, and do not replay across "
                             "routes. Baseline stays legacy but shares the room cutoff. Legacy "
                             "identity and speaker attribution stay receiver-local.",
        "selection_policy": "Original dispatches at authorized Self commitment, independent of MT. "
                            "Exact identity/revision/text/profile only. Ready-only uses compatible "
                            "results received by original arrival; wait gives the result the stated "
                            "deadline; race starts receiver MT unless a result is already cached, "
                            "allows the first result and charges any started call. A valid result on "
                            "a wait/race tie can win before timer/completion settlement. No additional "
                            "sender MT or cancellation credit.",
        "speculation": "Before-commit Self MT starts only on a separately supplied provisional "
                       "source/request already available at start. Offer only after completion and "
                       "commitment, while the commit is still the sender's current revision and "
                       "the source/request match the committed Self request exactly. Peer still "
                       "checks the committed original and its own profile.",
        "wait_ms": WAIT_MS,
        "activation_trace": trace,
        "baseline_trace": baseline_trace,
        "conditions": results,
        "asymmetric_cutover_control": _asymmetric_cutover(trace),
        "revision_delivery_controls": _revision_delivery_controls(trace),
        "cloud_preview_control": _cloud_preview(),
    }


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=True, indent=2))
