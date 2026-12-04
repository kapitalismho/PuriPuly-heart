from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import re
import secrets
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from puripuly_heart.core.vrchat_scene_parser import parse_vrchat_scene_line  # noqa: E402

LOG_DIR = Path.home() / "AppData" / "LocalLow" / "VRChat" / "VRChat"
OUT = Path("C:/tmp/puri-roster")
RESULTS = HERE / "roster_check_results.jsonl"
PROFILE_LABELS = {"--profile=0": "A", "--profile=1": "B"}
LABELS = ("A", "B")

ENVELOPE = re.compile(
    r"^\d{4}\.\d{2}\.\d{2} (\d{2}:\d{2}:\d{2}) (?:Log|Warning|Error|Debug)\s+-\s+(.*)$"
)
USER = r"(usr_[A-Za-z0-9\-]+)"
PLAYER = re.compile(r"^\[Behaviour\] OnPlayer(Joined|Left) (.*) \(" + USER + r"\)$")
IDLESS = re.compile(r"^\[Behaviour\] OnPlayer(Joined|Left) ")
LOCAL = re.compile(r'^\[Behaviour\] Initialized PlayerAPI "(.*)" is local$')
LOGIN = re.compile(r"post login checks for (.*) \(" + USER + r"\)$")
JOINING = re.compile(r"^\[Behaviour\] Joining (wrld_\S+)$")
TAG = re.compile(r"([A-Za-z]+)\((.*)\)")
EXPECTED_APP = {
    "joining": "InstanceTransition",
    "entering": "InstanceTransition",
    "left_room": "LeftRoom",
    "joined": "PlayerJoined",
    "left": "PlayerLeft",
    "joined_idless": "IdlessPresence",
    "left_idless": "IdlessPresence",
    "local": "LocalPlayerInitialized",
}


def hasher(salt: bytes):
    def h(kind: str, value: str) -> str:
        return kind + "_" + hmac.new(salt, value.encode("utf-8"), hashlib.sha256).hexdigest()[:10]

    return h


def instance_fields(raw: str, h) -> dict:
    head, *tags = raw.split("~")
    world, _, number = head.partition(":")
    fields = {"world": h("w", world), "number": h("x", number)}
    access = []
    for tag in tags:
        match = TAG.fullmatch(tag)
        key, value = (match[1], match[2]) if match else (tag, None)
        if key in ("region", "groupAccessType"):
            fields[key] = value
        else:
            fields[key] = True if value is None else h("v", value)
        if key != "region":
            access.append(f"{key}={value}" if key == "groupAccessType" else key)
    return {
        "instance": h("i", raw),
        "room": h("r", head),
        "access": "+".join(access) or "public",
        "fields": fields,
    }


def classify(payload: str, h) -> dict | None:
    if not payload.startswith("[Behaviour]"):
        login = LOGIN.search(payload)
        if login:
            return {"kind": "login", "name": h("n", login[1]), "user": h("u", login[2])}
        return None
    if payload.startswith("[Behaviour] Joining wrld_"):
        match = JOINING.match(payload)
        return (
            {"kind": "joining", **instance_fields(match[1], h)}
            if match
            else {"kind": "joining_unparsed"}
        )
    if payload.startswith("[Behaviour] Entering Room:"):
        return {"kind": "entering"}
    if payload == "[Behaviour] OnLeftRoom":
        return {"kind": "left_room"}
    if payload.startswith("[Behaviour] Going to Home Location"):
        return {"kind": "home"}
    match = PLAYER.match(payload)
    if match:
        return {"kind": match[1].lower(), "name": h("n", match[2]), "user": h("u", match[3])}
    match = IDLESS.match(payload)
    if match:
        return {"kind": match[1].lower() + "_idless"}
    match = LOCAL.match(payload)
    if match:
        return {"kind": "local", "name": h("n", match[1])}
    return None


def vrchat_processes():
    import psutil

    found = {}
    for proc in psutil.process_iter(["name"]):
        if (proc.info["name"] or "").casefold() != "vrchat.exe":
            continue
        try:
            flags = [arg for arg in proc.cmdline()[1:] if arg.startswith("--profile")]
            created = proc.create_time()
        except psutil.Error:
            continue
        label = PROFILE_LABELS.get(flags[0]) if len(flags) == 1 else None
        found[proc.pid] = {"proc": proc, "label": label or "?", "created": created}
    return found


def watch(args) -> None:
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    session_path = out / "session.json"
    if session_path.exists():
        session = json.loads(session_path.read_text(encoding="utf-8"))
    else:
        session = {"salt": secrets.token_hex(16), "since": time.time(), "runs": 0, "files": {}}
    session["runs"] += 1
    run = session["runs"]
    run_started = time.time()

    def save() -> None:
        session_path.write_text(json.dumps(session), encoding="utf-8")

    save()
    h = hasher(bytes.fromhex(session["salt"]))
    t0 = time.perf_counter()
    sink = (out / "events.jsonl").open("a", encoding="utf-8")

    def emit(**row) -> None:
        row = {"run": run, "t": round((time.perf_counter() - t0) * 1000), **row}
        sink.write(json.dumps(row) + "\n")
        sink.flush()

    emit(kind="watch_start")
    procs: dict[int, dict] = {}
    files: dict[str, dict] = {}
    first_scan = True
    next_scan = 0.0
    deadline = t0 + args.minutes * 60
    try:
        while time.perf_counter() < deadline:
            for pid in [pid for pid, info in procs.items() if not info["proc"].is_running()]:
                emit(kind="process_exit", label=procs.pop(pid)["label"])
            if time.perf_counter() >= next_scan:
                next_scan = time.perf_counter() + 0.5
                for pid, info in vrchat_processes().items():
                    if pid not in procs:
                        procs[pid] = info
                        emit(kind="process_start", label=info["label"], already_running=first_scan)
                first_scan = False
                for path in sorted(args.log_dir.glob("output_log_*.txt")):
                    if path.name in files:
                        continue
                    stat = path.stat()
                    born = getattr(stat, "st_birthtime", stat.st_ctime)
                    if path.name not in session["files"] and born < session["since"] - 1:
                        continue
                    label = session["files"].get(path.name)
                    if label is None:
                        owners = [info for info in procs.values() if info["created"] <= born + 2]
                        if owners:
                            label = max(owners, key=lambda info: info["created"])["label"]
                        else:
                            label = "A" if not session["files"] else "B"
                        session["files"][path.name] = label
                        save()
                    files[path.name] = {
                        "label": label,
                        "handle": path.open("rb"),
                        "buf": b"",
                        "backlog": born < run_started,
                        "behaviour": False,
                    }
                    emit(kind="log_found", label=label, backlog=born < run_started)
            for state in files.values():
                chunk = state["handle"].read()
                if not chunk:
                    continue
                *lines, state["buf"] = (state["buf"] + chunk).split(b"\n")
                backlog = state["backlog"]
                state["backlog"] = False
                for raw in lines:
                    line = raw.decode("utf-8", "replace").rstrip("\r ")
                    envelope = ENVELOPE.match(line)
                    if envelope is None:
                        continue
                    payload = envelope[2]
                    if not state["behaviour"] and payload.startswith("[Behaviour]"):
                        state["behaviour"] = True
                        emit(kind="behaviour_seen", label=state["label"], clock=envelope[1])
                    row = classify(payload, h)
                    if row is None:
                        continue
                    app = parse_vrchat_scene_line(line)
                    if app is not None:
                        row["app"] = type(app).__name__
                        if getattr(app, "user_id", None) is not None:
                            row["app_user_ok"] = h("u", app.user_id) == row.get("user")
                    emit(label=state["label"], clock=envelope[1], backlog=backlog, **row)
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    emit(kind="watch_end")


def load(out: Path) -> list[dict]:
    path = out / "events.jsonl"
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


class Names:
    def __init__(self, events: list[dict]):
        self.users: dict[str, str] = {}
        self.instances: dict[str, str] = {}
        for event in events:
            if event["kind"] == "login" and event.get("label") in LABELS:
                self.users.setdefault(event["user"], event["label"])

    def user(self, value: str) -> str:
        if value not in self.users:
            self.users[value] = f"X{sum(v.startswith('X') for v in self.users.values()) + 1}"
        return self.users[value]

    def instance(self, value: str | None) -> str:
        if value is None:
            return "-"
        if value not in self.instances:
            self.instances[value] = f"I{len(self.instances) + 1}"
        return self.instances[value]


def status(args) -> None:
    events = load(args.out)
    names = Names(events)
    state = {
        label: {
            "process": "not seen",
            "logging": False,
            "login": None,
            "instance": None,
            "access": None,
            "roster": set(),
            "local": [],
            "joined_names": {},
        }
        for label in LABELS
    }
    for event in events:
        current = state.get(event.get("label"))
        if current is None:
            continue
        kind = event["kind"]
        if kind == "process_start":
            current["process"] = "running"
        elif kind == "process_exit":
            current["process"] = "exited"
        elif kind == "behaviour_seen":
            current["logging"] = True
        elif kind == "login":
            current["login"] = event["user"]
        elif kind == "joining":
            current.update(
                instance=event["instance"],
                access=event["access"],
                roster=set(),
                local=[],
                joined_names={},
            )
        elif kind == "left_room":
            current.update(instance=None, access=None, roster=set(), local=[], joined_names={})
        elif kind == "joined":
            current["roster"].add(event["user"])
            current["joined_names"].setdefault(event["name"], []).append(event["user"])
        elif kind == "left":
            current["roster"].discard(event["user"])
        elif kind == "local":
            current["local"].append(event["name"])
    for label, current in state.items():
        matches = [
            user for name in current["local"] for user in current["joined_names"].get(name, [])
        ]
        own = names.user(matches[0]) if len(matches) == 1 else f"{len(matches)} matches"
        print(
            f"{label}: process {current['process']} | logging {'yes' if current['logging'] else 'no'}"
            f" | login {names.user(current['login']) if current['login'] else '-'}"
            f" | instance {names.instance(current['instance'])} {current['access'] or ''}"
            f" | roster {sorted(names.user(u) for u in current['roster'])} | own id {own}"
        )
    a, b = state["A"], state["B"]
    if a["instance"] and b["instance"]:
        print(
            f"same instance string: {a['instance'] == b['instance']} | same roster: {a['roster'] == b['roster']}"
        )
    unexpected = [e for e in events if "app" in e and EXPECTED_APP.get(e["kind"]) != e["app"]]
    bad_ids = [e for e in events if e.get("app_user_ok") is False]
    print(
        f"events {len(events)} | app parser mismatches {len(unexpected)} | id mismatches {len(bad_ids)}"
    )
    for event in events[-args.tail :]:
        detail = event.get("access") or ""
        if "user" in event:
            detail = names.user(event["user"])
        if "instance" in event:
            detail = f"{names.instance(event['instance'])} {event['access']}"
        print(
            f"  run {event['run']} t={event['t'] / 1000:8.1f}s {event.get('label', ''):1} {event['kind']} {detail}"
        )


def build_entries(events: list[dict]) -> tuple[list[dict], dict[str, str]]:
    entries, open_entries, logins, last_t = [], {}, {}, {}

    def close(entry, t, reason):
        entry["end"], entry["end_reason"] = t, reason
        entries.append(entry)

    for event in events:
        run, kind, label = event["run"], event["kind"], event.get("label")
        last_t[run] = max(last_t.get(run, 0), event["t"])
        if kind == "watch_start":
            for key, entry in list(open_entries.items()):
                if entry["run"] != run:
                    close(entry, last_t.get(entry["run"], entry["start"]), "watch_restart")
                    del open_entries[key]
            continue
        if label not in LABELS or event.get("backlog"):
            if kind == "login" and label in LABELS:
                logins.setdefault(label, event["user"])
            continue
        current = open_entries.get(label)
        if kind == "login":
            logins.setdefault(label, event["user"])
        elif kind == "joining":
            if current:
                close(current, event["t"], "joining")
            open_entries[label] = {
                "label": label,
                "run": run,
                "start": event["t"],
                "instance": event["instance"],
                "room": event["room"],
                "access": event["access"],
                "fields": event["fields"],
                "events": [],
            }
        elif current is None or current["run"] != run:
            continue
        elif kind in ("left_room", "process_exit"):
            close(current, event["t"], kind)
            del open_entries[label]
        else:
            current["events"].append(event)
    for entry in open_entries.values():
        close(entry, last_t[entry["run"]], "still_open")
    entries.sort(key=lambda entry: (entry["run"], entry["start"]))
    return entries, logins


def timeline(entry: dict) -> list[tuple[int, frozenset]]:
    roster, points = set(), [(entry["start"], frozenset())]
    for event in entry["events"]:
        if event["kind"] == "joined":
            roster.add(event["user"])
        elif event["kind"] == "left":
            roster.discard(event["user"])
        else:
            continue
        points.append((event["t"], frozenset(roster)))
    return points


def roster_at(points, t: int) -> frozenset:
    state = frozenset()
    for point, roster in points:
        if point > t:
            break
        state = roster
    return state


def own_matches(entry: dict) -> list[str]:
    local = {event["name"] for event in entry["events"] if event["kind"] == "local"}
    return [
        event["user"]
        for event in entry["events"]
        if event["kind"] == "joined" and event["name"] in local
    ]


def first_t(entry: dict, kind: str, user: str | None, after: int | None = None) -> int | None:
    for event in entry["events"]:
        if (
            event["kind"] == kind
            and event.get("user") == user
            and (after is None or event["t"] >= after)
        ):
            return event["t"]
    return None


def pair_row(a: dict, b: dict, names: Names) -> dict:
    lo, hi = max(a["start"], b["start"]), min(a["end"], b["end"])
    pa, pb = timeline(a), timeline(b)
    own = {entry["label"]: own_matches(entry) for entry in (a, b)}
    row = {
        "access": a["access"],
        "instance": names.instance(a["instance"]),
        "instance_equal": a["instance"] == b["instance"],
        "window_s": round((hi - lo) / 1000, 1),
    }
    if not row["instance_equal"]:
        keys = set(a["fields"]) | set(b["fields"])
        row["differing_fields"] = sorted(
            k for k in keys if a["fields"].get(k) != b["fields"].get(k)
        )
    row["own_id_matches"] = {label: len(users) for label, users in own.items()}
    check = hi
    leave = None
    if a["end"] != b["end"]:
        leaver, remaining = (a, b) if a["end"] < b["end"] else (b, a)
        lu = own[leaver["label"]][0] if len(own[leaver["label"]]) == 1 else None
        if lu and leaver["end_reason"] in ("left_room", "joining", "process_exit"):
            t_left = first_t(remaining, "left", lu, after=max(lo, leaver["end"] - 5000))
            t_home = next(
                (e["t"] for e in leaver["events"] if e["kind"] == "home" and e["t"] >= lo), None
            )
            leave = {
                "leaver": leaver["label"],
                "cause": leaver["end_reason"],
                "seen": t_left is not None,
                "lag_ms": None if t_left is None else t_left - leaver["end"],
                "home_to_seen_ms": None if None in (t_home, t_left) else t_left - t_home,
                "watched_s": round((remaining["end"] - leaver["end"]) / 1000, 1),
            }
            check = min(t for t in (hi, t_left, t_home) if t is not None) - 1
    ra, rb = roster_at(pa, check), roster_at(pb, check)
    changes = [t for t, _ in pa + pb if lo <= t <= check]
    row.update(
        roster_equal_settled=ra == rb,
        roster_a=sorted(names.user(u) for u in ra),
        roster_b=sorted(names.user(u) for u in rb),
        settled_s=round((check - max(changes, default=lo)) / 1000, 1),
    )
    newcomer, member = (a, b) if a["start"] > b["start"] else (b, a)
    nu = own[newcomer["label"]][0] if len(own[newcomer["label"]]) == 1 else None
    mu = own[member["label"]][0] if len(own[member["label"]]) == 1 else None
    if nu and mu:
        t_self = first_t(newcomer, "joined", nu)
        t_seen = first_t(member, "joined", nu, after=newcomer["start"])
        t_sees = first_t(newcomer, "joined", mu)
        agree = None
        if t_self is not None:
            for t in sorted({t for t, _ in pa + pb if t >= t_self}):
                ra_t, rb_t = roster_at(pa, t), roster_at(pb, t)
                if ra_t and ra_t == rb_t:
                    agree = t
                    break
        row["join"] = {
            "newcomer": newcomer["label"],
            "load_s": None if t_self is None else round((t_self - newcomer["start"]) / 1000, 1),
            "newcomer_lists_member_ms": None if None in (t_self, t_sees) else t_sees - t_self,
            "member_lists_newcomer_ms": None if None in (t_self, t_seen) else t_seen - t_self,
            "agree_ms": None if None in (t_self, agree) else agree - t_self,
        }
    if leave:
        row["leave"] = leave
    return row


def analyse(args) -> None:
    events = load(args.out)
    names = Names(events)
    entries, logins = build_entries(events)
    used, rows = set(), []
    for a in [entry for entry in entries if entry["label"] == "A"]:
        for b in [entry for entry in entries if entry["label"] == "B"]:
            if a["run"] != b["run"] or a["room"] != b["room"]:
                continue
            if min(a["end"], b["end"]) <= max(a["start"], b["start"]):
                continue
            rows.append({"kind": "pair", "step": len(rows) + 1, **pair_row(a, b, names)})
            used.update({id(a), id(b)})
    own_checks = {}
    for label in LABELS:
        mine = [entry for entry in entries if entry["label"] == label]
        exact = [entry for entry in mine if len(own_matches(entry)) == 1]
        login = logins.get(label)
        own_checks[label] = {
            "entries": len(mine),
            "exactly_one_match": len(exact),
            "matches_login": sum(1 for entry in exact if own_matches(entry)[0] == login)
            if login
            else None,
        }
    unexpected = [e for e in events if "app" in e and EXPECTED_APP.get(e["kind"]) != e["app"]]
    summary = {
        "kind": "summary",
        "pairs": len(rows),
        "unpaired_entries": [
            {"label": entry["label"], "access": entry["access"], "end": entry["end_reason"]}
            for entry in entries
            if id(entry) not in used
        ],
        "own_id": own_checks,
        "app_parser_mismatches": len(unexpected),
        "app_id_mismatches": sum(1 for e in events if e.get("app_user_ok") is False),
        "idless_lines": sum(1 for e in events if e["kind"].endswith("_idless")),
        "unparsed_joining": sum(1 for e in events if e["kind"] == "joining_unparsed"),
        "watcher_runs": len({e["run"] for e in events}),
    }
    for row in rows + [summary]:
        print(json.dumps(row, ensure_ascii=False))
    if args.write:
        with args.write.open("w", encoding="utf-8") as handle:
            for row in rows + [summary]:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def kill_b(args) -> None:
    targets = [info["proc"] for info in vrchat_processes().values() if info["label"] == "B"]
    if len(targets) != 1:
        raise SystemExit(f"expected one VRChat --profile=1 process, found {len(targets)}")
    targets[0].kill()
    print("B killed")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare two VRChat accounts' rosters in one instance."
    )
    parser.add_argument("--out", type=Path, default=OUT)
    commands = parser.add_subparsers(dest="command", required=True)
    watch_parser = commands.add_parser("watch")
    watch_parser.add_argument("--minutes", type=float, default=115)
    watch_parser.add_argument("--log-dir", type=Path, default=LOG_DIR)
    status_parser = commands.add_parser("status")
    status_parser.add_argument("--tail", type=int, default=15)
    analyse_parser = commands.add_parser("analyse")
    analyse_parser.add_argument("--write", type=Path, nargs="?", const=RESULTS)
    commands.add_parser("kill-b")
    args = parser.parse_args()
    {"watch": watch, "status": status, "analyse": analyse, "kill-b": kill_b}[args.command](args)


if __name__ == "__main__":
    main()
