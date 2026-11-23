from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from heapq import heappop, heappush
from itertools import combinations, count
from typing import Any

LISTEN_MS = 100
OBSERVE_MS = 300
DIAL_MS = 120
LEASE_MS = 3_000
RENEW_MS = 2_200
BACKOFF_MS = (300, 600, 1_200, 2_400)
SEARCH_ATTEMPTS = 4
TOPIC_LOOKUP_MS = 350
TOPIC_RESCAN_MS = 700
WORKER_FORWARD_MS = 20
DO_HANDLER_MS = 5
WORKER_RETURN_MS = 20
ALARM_HANDLER_MS = 2

SPARSE = "http_sparse_renew"
BOUNDED_SPARSE = "http_sparse_renew_bounded"
STRATEGIES = ("http_event_only", SPARSE, "hyperswarm_topic_only", "keyed_invitation", BOUNDED_SPARSE)
Member = str
Key = tuple[Member, int]
Pair = tuple[Member, Member]


@dataclass(frozen=True)
class Arrival:
    member: Member
    platform_ms: int = 0
    puri_ms: int = 0


@dataclass(frozen=True)
class Invite:
    at_ms: int
    to: Member
    key: Key
    session: str = "room"


@dataclass(frozen=True)
class Fault:
    start_ms: int
    end_ms: int
    pair: Pair
    reason: str


@dataclass(frozen=True)
class Scenario:
    name: str
    until_ms: int
    arrivals: tuple[Arrival, ...]
    invites: tuple[Invite, ...]
    link_faults: tuple[Fault, ...] = ()
    worker_unreachable: tuple[int, int] = (0, 0)
    do_unavailable: tuple[int, int] = (0, 0)
    sleep: tuple[Member, int, int] | None = None
    self_unready: tuple[Member, int] | None = None
    manual_retry_ms: int | None = None


LATE_PURI_START = Scenario(
    "late_puri_start_after_expiry", 13_000,
    (Arrival("A"), Arrival("B"), Arrival("C", puri_ms=8_200)),
    (
        Invite(50, "B", ("A", 1)), Invite(120, "A", ("C", 1)),
        Invite(8_050, "C", ("A", 1)), Invite(8_050, "C", ("B", 1)),
    ),
)

SCENARIOS = (
    Scenario(
        "simultaneous_register", 6_500, (Arrival("A"), Arrival("B")),
        (Invite(50, "B", ("A", 1)),), self_unready=("B", 1_700),
    ),
    LATE_PURI_START,
    Scenario(
        "delayed_platform_join_after_coverage", 13_000,
        (Arrival("A"), Arrival("B"), Arrival("C", platform_ms=6_500, puri_ms=6_500)),
        (Invite(50, "B", ("A", 1)), Invite(6_560, "C", ("A", 1)), Invite(6_560, "C", ("B", 1))),
    ),
    Scenario(
        "outage_sleep_wake_and_key_rotation", 13_000,
        (Arrival("A"), Arrival("B"), Arrival("C"), Arrival("D")),
        (
            Invite(50, "B", ("A", 1)), Invite(50, "C", ("A", 1)), Invite(50, "C", ("B", 1)),
            Invite(50, "D", ("A", 1)), Invite(50, "D", ("B", 1)), Invite(50, "D", ("C", 1)),
            Invite(5_500, "D", ("C", 2)),
        ),
        link_faults=(Fault(1_900, 5_400, ("C", "D"), "transport_blocked"),),
        worker_unreachable=(2_250, 4_250), do_unavailable=(4_250, 5_000),
        sleep=("C", 1_900, 2_900), manual_retry_ms=7_600,
    ),
    Scenario(
        "failed_session_auth_and_persistent_transport", 8_000,
        (Arrival("A"), Arrival("B"), Arrival("C")),
        (
            Invite(40, "B", ("A", 1), "other-room"), Invite(50, "B", ("A", 1)),
            Invite(50, "C", ("A", 1)), Invite(50, "C", ("B", 1)),
        ),
        link_faults=(
            Fault(0, 1_250, ("A", "C"), "session_mismatch"),
            Fault(1_250, 8_001, ("A", "C"), "transport_blocked"),
            Fault(0, 1_900, ("B", "C"), "authentication_rejected"),
        ),
        manual_retry_ms=2_300,
    ),
)


@dataclass
class Client:
    key: Key
    listening: bool = False
    roster: set[Member] = field(default_factory=set)
    edges: dict[Member, int] = field(default_factory=dict)
    invites: list[Invite] = field(default_factory=list)
    covered: bool = False
    topic_since: int | None = None
    timer: int = 0
    http_busy: int | None = None
    deferred_trigger: str | None = None
    backoff_step: int = 0
    search_episode: int = 0
    search_attempts_left: int = 0


def _key_name(key: Key) -> str:
    return f"{key[0]}:{key[1]}"


def _pair(left: Member, right: Member) -> Pair:
    return (left, right) if left < right else (right, left)


def _union_ms(windows: list[tuple[int, int]], end_ms: int) -> int:
    total = end = 0
    for start, stop in windows:
        total += max(0, min(stop, end_ms) - max(start, end))
        end = max(end, stop)
    return total


class Replay:
    def __init__(self, scenario: Scenario, strategy: str):
        self.scenario = scenario
        self.strategy = strategy
        self.bounded_search = strategy == BOUNDED_SPARSE
        self.clients = {a.member: Client((a.member, 1)) for a in scenario.arrivals}
        self.now = 0
        self.queue: list[tuple[int, int, Callable[..., None], tuple[Any, ...]]] = []
        self.sequence = count()
        self.activity: Counter[str] = Counter()
        self.registry: dict[Key, tuple[int, int]] = {}
        self.alarm_at: int | None = None
        self.do_windows: list[tuple[int, int]] = []
        self.active: dict[Pair, int] = {}
        self.establishing: set[tuple[Key, Key]] = set()
        self.events: list[dict[str, Any]] = []
        self.attempts: list[dict[str, Any]] = []
        self.edges: list[dict[str, Any]] = []
        self.requests: list[dict[str, Any]] = []

    def schedule(self, at_ms: int, action: Callable[..., None], *args: Any) -> None:
        if at_ms <= self.scenario.until_ms:
            heappush(self.queue, (at_ms, next(self.sequence), action, args))

    def event(self, kind: str, **fields: Any) -> None:
        self.events.append({"at_ms": self.now, "event": kind, **fields})

    def run(self) -> dict[str, Any]:
        scenario = self.scenario
        for arrival in scenario.arrivals:
            self.schedule(arrival.platform_ms, self.join)
            self.schedule(arrival.puri_ms, self.start, arrival.member)
        if self.strategy == "keyed_invitation":
            for invite in scenario.invites:
                self.schedule(invite.at_ms, self.invite, invite)
        if scenario.sleep is not None:
            member, down, wake = scenario.sleep
            self.schedule(down, self.sleep, member)
            self.schedule(wake, self.wake, member)
        if scenario.self_unready is not None:
            member, ready_at = scenario.self_unready
            self.schedule(0, self.readiness_input, member, False)
            self.schedule(ready_at, self.readiness_input, member, True)
        if scenario.manual_retry_ms is not None:
            for member in self.clients:
                self.schedule(scenario.manual_retry_ms, self.search, member, "manual_retry")
        while self.queue:
            self.now, _, action, args = heappop(self.queue)
            action(*args)
        return self.result()

    def readiness_input(self, member: Member, ready: bool) -> None:
        self.event("self_readiness_input_not_used_for_discovery", member=member, ready=ready)

    def join(self) -> None:
        for arrival in self.scenario.arrivals:
            if arrival.puri_ms < self.now:
                self.schedule(self.now + OBSERVE_MS, self.observe_roster, arrival.member, self.roster())

    def roster(self) -> set[Member]:
        return {arrival.member for arrival in self.scenario.arrivals if arrival.platform_ms <= self.now}

    def start(self, member: Member) -> None:
        self.event("puri_start", member=member)
        self.schedule(self.now + OBSERVE_MS, self.observe_roster, member, self.roster())
        self.schedule(self.now + LISTEN_MS, self.listener, member, "listener_started")

    def observe_roster(self, member: Member, roster: set[Member]) -> None:
        client = self.clients[member]
        if client.roster != roster:
            roster_changed = bool(client.roster)
            client.roster = roster
            self.event("observed_roster", member=member, roster=sorted(roster))
            self.update_coverage(member)
            self.search(member, "roster_observed", reopen=roster_changed)

    def listener(self, member: Member, trigger: str) -> None:
        client = self.clients[member]
        client.listening = True
        self.event("listener_ready", member=member, key=_key_name(client.key))
        self.update_coverage(member)
        self.search(member, trigger)

    def sleep(self, member: Member) -> None:
        client = self.clients[member]
        old_key = client.key
        client.key = (member, old_key[1] + 1)
        client.listening = False
        client.http_busy = None
        client.deferred_trigger = None
        client.timer += 1
        self.stop_topic(member)
        self.event("key_retired", member=member, key=_key_name(old_key))
        for pair, index in list(self.active.items()):
            if member in pair:
                del self.active[pair]
                self.edges[index]["closed_at_ms"] = self.now
                self.schedule(self.now + OBSERVE_MS, self.observe_close, pair, index)
        self.update_coverage(member)

    def wake(self, member: Member) -> None:
        self.event("network_wake", member=member)
        self.schedule(self.now + LISTEN_MS, self.listener, member, "network_wake")

    def update_coverage(self, member: Member) -> None:
        client = self.clients[member]
        covered = (
            client.listening and 2 <= len(client.roster) <= 4
            and client.roster == {member, *client.edges}
        )
        if client.covered != covered:
            client.covered = covered
            self.event("observed_connection_coverage", member=member, complete=covered)
            if covered:
                client.timer += 1
                client.deferred_trigger = None
                self.stop_topic(member)

    def observe_close(self, pair: Pair, index: int) -> None:
        self.edges[index]["close_observed_at_ms"] = self.now
        for member, peer in (pair, pair[::-1]):
            client = self.clients[member]
            self.activity["p2p_close_observations"] += 1
            if client.edges.get(peer) == index:
                had_coverage = client.covered
                del client.edges[peer]
                self.update_coverage(member)
                self.search(member, "edge_loss_observed", reopen=had_coverage)

    def search(self, member: Member, trigger: str, *, reopen: bool = False) -> None:
        client = self.clients[member]
        if not client.listening or client.covered:
            return
        if self.strategy == "hyperswarm_topic_only":
            if client.topic_since is None:
                client.topic_since = self.now
                self.activity["topic_subscriptions"] += 1
                self.schedule(self.now + TOPIC_LOOKUP_MS, self.topic_scan, member, self.now)
        elif self.strategy == "keyed_invitation":
            for invite in client.invites:
                self.dial(member, invite.key, "invitation", invite.at_ms)
        else:
            if self.bounded_search and (reopen or trigger in ("listener_started", "network_wake", "manual_retry")):
                client.search_episode += 1
                client.search_attempts_left = SEARCH_ATTEMPTS
                self.event("http_search_opened", member=member, trigger=trigger, episode=client.search_episode)
            if trigger not in ("lease_renewal", "backoff_retry"):
                client.timer += 1
                client.backoff_step = 0
            if client.http_busy is not None:
                client.deferred_trigger = trigger
            else:
                self.http_start(member, trigger)

    def stop_topic(self, member: Member) -> None:
        client = self.clients[member]
        if client.topic_since is not None:
            self.activity["topic_subscribed_client_ms"] += self.now - client.topic_since
            self.activity["topic_unsubscriptions"] += 1
            client.topic_since = None

    def topic_scan(self, member: Member, subscribed_since: int) -> None:
        if self.clients[member].topic_since != subscribed_since:
            return
        self.activity["topic_lookup_rounds"] += 1
        for peer, client in self.clients.items():
            if peer != member and client.topic_since is not None:
                self.dial(member, client.key, "topic")
        self.schedule(self.now + TOPIC_RESCAN_MS, self.topic_scan, member, subscribed_since)

    def invite(self, invite: Invite) -> None:
        self.activity["invitations_received"] += 1
        if invite.session != "room":
            self.activity["invitation_scope_rejections"] += 1
            self.event("invitation_scope_rejected", member=invite.to, key=_key_name(invite.key))
            return
        self.clients[invite.to].invites.append(invite)
        self.search(invite.to, "invitation_received")

    def http_start(self, member: Member, trigger: str) -> None:
        client = self.clients[member]
        if self.bounded_search:
            if not client.search_attempts_left:
                return
            client.search_attempts_left -= 1
            if not client.search_attempts_left:
                self.event("http_search_budget_spent", member=member, episode=client.search_episode)
        index = len(self.requests)
        client.http_busy = index
        request = {
            "sent_at_ms": self.now, "member": member, "key": _key_name(client.key), "trigger": trigger,
            "worker_received": False, "do_received": False, "result": "pending",
        }
        if self.bounded_search:
            request.update(search_episode=client.search_episode, search_attempts_left=client.search_attempts_left)
        self.requests.append(request)
        if trigger == "backoff_retry":
            self.activity["http_backoff_retries"] += 1
        start, stop = self.scenario.worker_unreachable
        if start <= self.now < stop:
            self.schedule(self.now + WORKER_FORWARD_MS + WORKER_RETURN_MS, self.http_finish,
                          member, index, "worker_unreachable", ())
            return
        request["worker_received"] = True
        self.schedule(self.now + WORKER_FORWARD_MS, self.http_atomic, member, client.key, index)

    def http_atomic(self, member: Member, key: Key, index: int) -> None:
        start, stop = self.scenario.do_unavailable
        if start <= self.now < stop:
            self.schedule(self.now + WORKER_RETURN_MS, self.http_finish, member, index, "do_unavailable", ())
            return
        request = self.requests[index]
        request["do_received"] = True
        request["atomic_at_ms"] = self.now
        self.do_windows.append((self.now, self.now + DO_HANDLER_MS))
        inserted_at = self.registry[key][0] if key in self.registry else self.now
        self.registry[key] = inserted_at, self.now + LEASE_MS
        self.activity["storage_upsert_rows"] += 1
        self.activity["storage_list_rows_examined"] += len(self.registry)
        self.activity["storage_peak_rows"] = max(self.activity["storage_peak_rows"], len(self.registry))
        candidates = tuple(sorted(peer for peer, (_, expires) in self.registry.items()
                                  if peer[0] != member and expires > self.now))
        request["candidates"] = [_key_name(peer) for peer in candidates]
        self.set_alarm(self.now + LEASE_MS)
        self.schedule(self.now + DO_HANDLER_MS + WORKER_RETURN_MS, self.http_finish,
                      member, index, "registered", candidates)

    def set_alarm(self, at_ms: int) -> None:
        if self.alarm_at is None or at_ms < self.alarm_at:
            self.alarm_at = at_ms
            self.activity["storage_alarm_sets"] += 1
            self.schedule(at_ms, self.expire, at_ms)

    def expire(self, at_ms: int) -> None:
        if self.alarm_at != at_ms:
            return
        self.alarm_at = None
        self.do_windows.append((self.now, self.now + ALARM_HANDLER_MS))
        self.activity["do_alarms"] += 1
        self.activity["storage_alarm_rows_examined"] += len(self.registry)
        for key, (inserted, expires) in list(self.registry.items()):
            if expires <= self.now:
                del self.registry[key]
                self.activity["storage_deleted_rows"] += 1
                self.activity["storage_retained_row_ms"] += self.now - inserted
                self.event("record_expired", key=_key_name(key))
        if self.registry:
            self.set_alarm(min(expires for _, expires in self.registry.values()))

    def http_finish(self, member: Member, index: int, result: str, candidates: tuple[Key, ...]) -> None:
        request = self.requests[index]
        request.update(result=result, finished_at_ms=self.now)
        client = self.clients[member]
        if client.http_busy != index:
            request["discarded_on_retired_client"] = True
            return
        client.http_busy = None
        if client.covered or not client.listening:
            return
        if result == "registered":
            client.backoff_step = 0
            for peer in candidates:
                self.dial(member, peer, "http")
        if client.deferred_trigger is not None:
            trigger, client.deferred_trigger = client.deferred_trigger, None
            self.http_start(member, trigger)
            return
        if self.strategy not in (SPARSE, BOUNDED_SPARSE):
            return
        if self.bounded_search and not client.search_attempts_left:
            return
        if result == "registered":
            self.set_http_timer(member, RENEW_MS, "lease_renewal")
        elif client.backoff_step < len(BACKOFF_MS):
            self.set_http_timer(member, BACKOFF_MS[client.backoff_step], "backoff_retry")
            client.backoff_step += 1
        else:
            self.activity["http_backoff_exhausted"] += 1

    def set_http_timer(self, member: Member, delay_ms: int, trigger: str) -> None:
        client = self.clients[member]
        client.timer += 1
        self.schedule(self.now + delay_ms, self.http_timer, member, client.timer, trigger)

    def http_timer(self, member: Member, token: int, trigger: str) -> None:
        if self.clients[member].timer == token:
            self.search(member, trigger)

    def dial(self, member: Member, target: Key, via: str, candidate_at_ms: int | None = None) -> None:
        client = self.clients[member]
        peer = target[0]
        key_pair = (client.key, target) if member < peer else (target, client.key)
        if peer in client.edges or key_pair in self.establishing:
            return
        self.establishing.add(key_pair)
        index = len(self.attempts)
        self.attempts.append({
            "from_key": _key_name(client.key), "to_key": _key_name(target), "via": via,
            "pair": list(_pair(member, peer)),
            "candidate_observed_at_ms": self.now if candidate_at_ms is None else candidate_at_ms,
            "dial_at_ms": self.now, "result": "pending",
        })
        self.schedule(self.now + DIAL_MS, self.finish_dial, client.key, target, key_pair, index)

    def finish_dial(self, source: Key, target: Key, key_pair: tuple[Key, Key], attempt: int) -> None:
        self.establishing.remove(key_pair)
        member, peer = source[0], target[0]
        pair = _pair(member, peer)
        left, right = self.clients[member], self.clients[peer]
        if left.key != source:
            result = "source_retired"
        elif right.key != target:
            result = "retired_key"
        elif not left.listening or not right.listening:
            result = "listener_unavailable"
        else:
            result = next((fault.reason for fault in self.scenario.link_faults
                           if fault.pair == pair and fault.start_ms <= self.now < fault.end_ms), "connected")
        self.attempts[attempt].update(result=result, finished_at_ms=self.now)
        if result == "connected":
            index = len(self.edges)
            self.active[pair] = index
            self.edges.append({
                "pair": list(pair), "opened_at_ms": self.now, "attempt_index": attempt,
                "closed_at_ms": None, "close_observed_at_ms": None,
            })
            left.edges[peer] = right.edges[member] = index
            self.update_coverage(member)
            self.update_coverage(peer)

    def timing(self) -> list[dict[str, Any]]:
        timings = []
        for left, right in combinations(self.scenario.arrivals, 2):
            pair = [left.member, right.member]
            opportunity = max(left.puri_ms, right.puri_ms) + LISTEN_MS
            dials = [attempt for attempt in self.attempts if attempt["pair"] == pair]
            edges = [edge for edge in self.edges if edge["pair"] == pair]
            first = edges[0]["opened_at_ms"] if edges else None
            reconnect = []
            for index, edge in enumerate(edges):
                lost = edge["closed_at_ms"]
                if lost is not None:
                    next_open = edges[index + 1]["opened_at_ms"] if index + 1 < len(edges) else None
                    observed = edge["close_observed_at_ms"]
                    next_dial = next((dial["dial_at_ms"] for dial in dials if lost <= dial["dial_at_ms"]
                                      and (next_open is None or dial["dial_at_ms"] < next_open)), None)
                    reconnect.append({
                        "lost_at_ms": lost, "observed_at_ms": observed, "reopened_at_ms": next_open,
                        "first_dial_after_loss_at_ms": next_dial,
                        "from_loss_ms": next_open - lost if next_open is not None else None,
                        "from_observation_ms": next_open - observed if next_open is not None and observed is not None else None,
                    })
            candidate = min((attempt["candidate_observed_at_ms"] for attempt in dials), default=None)
            completed = next((attempt for attempt in dials if attempt["result"] == "connected"), None)
            timings.append({
                "pair": pair, "both_initial_listeners_due_at_ms": opportunity,
                "first_dial_at_ms": dials[0]["dial_at_ms"] if dials else None,
                "first_selected_candidate_at_ms": candidate,
                "first_selected_candidate_minus_both_listeners_ms": candidate - opportunity if candidate is not None else None,
                "first_established_at_ms": first,
                "from_both_listeners_to_established_ms": first - opportunity if first is not None else None,
                "successful_dial_to_first_established_ms": first - completed["dial_at_ms"] if completed else None,
                "reconnects": reconnect,
            })
        return timings

    def result(self) -> dict[str, Any]:
        end = self.scenario.until_ms
        counts = self.activity
        request_results = Counter(request["result"] for request in self.requests)
        attempt_results = Counter(attempt["result"] for attempt in self.attempts)
        do_registers = sum(request["do_received"] for request in self.requests)
        return {
            "edge_timings": self.timing(),
            "open_edges_at_end": [list(pair) for pair in sorted(self.active)],
            "observed_coverage_at_end": sorted(member for member, client in self.clients.items() if client.covered),
            "dial_outcomes": dict(attempt_results),
            "client_activity": {
                "http_attempts": len(self.requests), "http_outcomes": dict(request_results),
                "http_by_trigger": dict(Counter(request["trigger"] for request in self.requests)),
                "http_backoff_retries": counts["http_backoff_retries"],
                "http_backoff_exhausted": counts["http_backoff_exhausted"],
                "topic_subscriptions": counts["topic_subscriptions"],
                "topic_unsubscriptions": counts["topic_unsubscriptions"],
                "topic_lookup_rounds": counts["topic_lookup_rounds"],
                "topic_subscribed_client_ms": counts["topic_subscribed_client_ms"] + sum(
                    end - client.topic_since for client in self.clients.values() if client.topic_since is not None),
                "invitations_received": counts["invitations_received"],
                "invitation_scope_rejections": counts["invitation_scope_rejections"],
                "p2p_dials": len(self.attempts), "p2p_close_observations": counts["p2p_close_observations"],
                "p2p_open_edge_ms": sum((edge["closed_at_ms"] or end) - edge["opened_at_ms"] for edge in self.edges),
            },
            "http_usage": {
                "worker_requests": sum(request["worker_received"] for request in self.requests),
                "worker_request_elapsed_ms_sum_assumed": sum(
                    request.get("finished_at_ms", end) - request["sent_at_ms"]
                    for request in self.requests if request["worker_received"]),
                "do_requests": do_registers + counts["do_alarms"],
                "do_register_and_list_requests": do_registers,
                "do_alarm_requests": counts["do_alarms"],
                "do_active_window_union_ms_assumed": _union_ms(self.do_windows, end),
                "do_continuous_first_to_last_window_ms_assumed": (
                    min(max(stop for _, stop in self.do_windows), end) - self.do_windows[0][0] if self.do_windows else 0),
                "storage_list_rows_examined": counts["storage_list_rows_examined"],
                "storage_alarm_rows_examined": counts["storage_alarm_rows_examined"],
                "storage_upsert_rows": counts["storage_upsert_rows"],
                "storage_deleted_rows": counts["storage_deleted_rows"],
                "storage_alarm_sets": counts["storage_alarm_sets"],
                "storage_peak_rows": counts["storage_peak_rows"],
                "storage_retained_row_ms": counts["storage_retained_row_ms"] + sum(
                    end - inserted for inserted, _ in self.registry.values()),
                "retained_records_at_end": {_key_name(key): expires for key, (_, expires) in self.registry.items()},
            },
            "edges": self.edges, "events": self.events, "dial_attempts": self.attempts, "http_requests": self.requests,
        }


def _scenario_result(scenario: Scenario, strategies: tuple[str, ...]) -> dict[str, Any]:
    return {
        "name": scenario.name,
        "until_ms": scenario.until_ms,
        "inputs": {
            "arrivals": [vars(arrival).copy() for arrival in scenario.arrivals],
            "invitations": [
                {"at_ms": invite.at_ms, "to": invite.to, "key": _key_name(invite.key), "session": invite.session}
                for invite in scenario.invites
            ],
            "link_faults": [{**vars(fault), "pair": list(fault.pair)} for fault in scenario.link_faults],
            "worker_unreachable_ms": list(scenario.worker_unreachable),
            "do_unavailable_ms": list(scenario.do_unavailable),
            "sleep_and_rekey_then_wake": list(scenario.sleep) if scenario.sleep else None,
            "initially_unready_until_ms": list(scenario.self_unready) if scenario.self_unready else None,
            "manual_retry_ms": scenario.manual_retry_ms,
        },
        "strategies": {strategy: Replay(scenario, strategy).run() for strategy in strategies},
    }


def run() -> dict[str, Any]:
    return {
        "evidence": "offline synthetic event replay; not an activation, cloud billing, DHT or real network measurement",
        "assumptions": {
            "unit": "simulated elapsed milliseconds, observed from time zero through each scenario's until_ms",
            "observer_delay_ms": OBSERVE_MS,
            "startup_and_wake_listener_delay_ms": LISTEN_MS,
            "checks": "Correct listening keys, usable transport, matching room session and authenticated member binding are separate from Self/sharing/platform readiness. The fixture supplies binding and scripted check outcomes, not an authentication protocol. Connections are not activation or permission to send content.",
            "registry": "One object per room; atomic upsert then list on serial arrival order. Ties use event insertion order. Expired records are never returned. Metadata is room scope, listening public key and expiry; participant labels are synthetic instrumentation, not trusted Worker identities.",
            "lease_ms": LEASE_MS,
            "sparse_renew_after_reply_ms": RENEW_MS,
            "http_backoff_after_failed_reply_ms": list(BACKOFF_MS),
            "stop_rule": "Discovery can resume on listener availability, changed observed roster, observed edge loss or explicit retry. Complete observed authenticated mesh coverage stops new HTTP calls and topic lookup without closing connections. There is no Worker-up notification. Unbounded sparse mode renews while uncovered; its finite HTTP failure streak budget resets after a successful register/list.",
            "bounded_http_attempts_per_client_episode": SEARCH_ATTEMPTS,
            "bounded_http_search": "Count every sent request (initial, event-triggered, renewal or backoff), even if it never reaches the Worker. A successful reply can still supply a candidate but cannot replenish attempts. A new listener, a change to a previously observed roster, loss after observed complete coverage, or explicit retry opens a new episode. The first roster observation and losses while already uncovered share the current budget. When spent, send no more requests until a new episode; let metadata expire without closing healthy edges.",
            "manual_retry": "Each running participant is given a separate explicit same-room retry at the fixture time. This does not assume a broadcast mechanism from one disconnected newcomer to the others.",
            "topic": "Synthetic subscription/advertisement and lookup rounds; no keyed redial path or claim about real DHT packets, timers, cost or success.",
            "topic_first_and_repeat_lookup_ms": [TOPIC_LOOKUP_MS, TOPIC_RESCAN_MS],
            "invitations": "Manually delivered room scope and explicit target public keys; same-scope tokens can be retried on local events. No lookup or member gossip; covering a mesh can need more than one key and rotating a key can require a fresh invitation. Neither method changes transport reachability.",
            "dial_ms": DIAL_MS,
            "usage": "Client attempts include failures before Worker ingress. In this fixture the DO outage is Worker-to-DO forwarding failure; expiry alarms still run. The simulated DO handles an atomic upsert/list or a coalesced expiry alarm. Wall-duration sums/unions are assumptions, not Worker CPU or billed DO GB-s; no idle tails, platform rounding, other account use or pricing modeled.",
            "worker_forward_and_reply_ms": [WORKER_FORWARD_MS, WORKER_RETURN_MS],
            "do_register_and_alarm_window_ms": [DO_HANDLER_MS, ALARM_HANDLER_MS],
            "storage": "Logical plan scans stored rows for each list and alarm, writes one upsert per committed call, deletes expired rows, and sets the next alarm separately. Retention counts row-ms through observed deletion or scenario end, not production bytes, indexes or billing units.",
            "health": "The link-loss observation is a delayed fixture notification; socket lifetime is reported without estimating keepalive packets or resource use. Healthy edges remain open during outage and unrelated losses.",
            "latency": "Initial discovery is the earliest observation of a candidate selected for a dial, possibly before both scheduled listeners are up (e.g. an invitation). Establishment and reconnect include their own explicit reference times. Null is missing by observation end, not a zero or an assumed future success.",
        },
        "scenarios": [_scenario_result(scenario, STRATEGIES) for scenario in SCENARIOS],
        "sparse_budget_sensitivity": [
            _scenario_result(scenario, (SPARSE, BOUNDED_SPARSE))
            for scenario in (
                replace(LATE_PURI_START, name="puri_absent_through_observation", until_ms=24_000,
                        arrivals=(Arrival("A"), Arrival("B"), Arrival("C", puri_ms=30_000))),
                replace(LATE_PURI_START, name="extended_late_start_no_retry", until_ms=24_000),
                replace(LATE_PURI_START, name="extended_late_start_with_retry", until_ms=24_000,
                        manual_retry_ms=18_000),
            )
        ],
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
