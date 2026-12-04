from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

LOSS_MS = 1000.0


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def first(rows, **match):
    for row in rows:
        if all(row.get(k) == v for k, v in match.items()):
            return row
    return None


def pct(values, q):
    if not values:
        return None
    values = sorted(values)
    return round(values[min(len(values) - 1, int(q * (len(values) - 1) + 0.5))], 1)


def matrix(directory: Path) -> list[dict]:
    out = []
    for path in sorted((directory / "matrix").glob("*.jsonl")):
        rows = load(path)
        case = first(rows, ev="case")
        started = first(rows, ev="peers_started")["t"]
        result = first(rows, ev="result")
        opened = first(rows, node="a", ev="attempt_open", target="b")
        errors = [r for r in rows if r["ev"] == "attempt_error" and r["target"] == "b"]
        attempts = [r for r in rows if r["ev"] == "attempt" and r["node"] == "a" and r["target"] == "b"]
        states = [r for r in rows if r["ev"] in ("ready", "state") and r["node"] in ("a", "b")]
        randomized = {n: any(r.get("randomized") for r in states if r["node"] == n) for n in ("a", "b")}
        out.append({
            "a": case["a"], "b": case["b"], "rep": case["rep"],
            "connected": bool(result and result.get("exchanged")),
            "first_open_ms": round(opened["t"] - started, 1) if opened else None,
            "attempts": len(attempts),
            "error_codes": dict(Counter(r["code"] for r in errors)),
            "first_error_ms": round(errors[0]["t"] - started, 1) if errors else None,
            "randomized": randomized,
        })
    return out


def deliveries(rows, node, remote, start=None, end=None, path=None):
    return [r for r in rows if r["ev"] == "rx" and r["node"] == node and r["remote"] == remote
            and (start is None or r["t"] >= start) and (end is None or r["t"] < end)
            and (path is None or r.get("path", "direct") == path)]


def latency(rx):
    return [r["t"] - r["sent"] for r in rx]


def gaps(rx):
    times = [r["t"] for r in rx]
    return [b - a for a, b in zip(times, times[1:])]


def first_unique(rx):
    seen, out = set(), []
    for r in sorted(rx, key=lambda r: r["t"]):
        if r["seq"] not in seen:
            seen.add(r["seq"])
            out.append(r)
    return out


def relay(directory: Path) -> dict:
    out = {}
    for path in sorted((directory / "relay").glob("*.jsonl")):
        rows = load(path)
        case = first(rows, ev="case")
        if not case or "kinds" not in case:
            continue
        names = sorted(case["kinds"])
        started = first(rows, ev="peers_started")["t"]
        fault = first(rows, ev="fault")["t"]
        end = first(rows, ev="end")["t"]
        hosts = {r["node"]: r["host"] for r in rows if r["ev"] == "ready" and r["node"] in names}
        pairs = {}
        for i, x in enumerate(names):
            for y in names[i + 1:]:
                opens = [r for r in rows if r["ev"] == "open" and {r["node"], r["remote"]} == {x, y}]
                closes = [r for r in rows if r["ev"] == "close" and r["t"] >= fault and {r["node"], r["remote"]} == {x, y}]
                row = {
                    "first_open_ms": round(min(o["t"] for o in opens) - started, 1) if opens else None,
                    "relayed_by_c": any(o.get("remoteHost") == hosts.get("c") for o in opens) and "c" not in (x, y),
                    "close_after_fault_ms": round(min(r["t"] for r in closes) - fault, 1) if closes else None,
                }
                for p in sorted({r.get("path", "direct") for r in rows if r["ev"] == "rx" and {r["node"], r["remote"]} == {x, y}}):
                    before = deliveries(rows, x, y, end=fault, path=p) + deliveries(rows, y, x, end=fault, path=p)
                    after = deliveries(rows, x, y, start=fault, path=p) + deliveries(rows, y, x, start=fault, path=p)
                    row[p] = {
                        "first_rx_ms": round(min(r["t"] for r in before) - started, 1) if before else None,
                        "one_way_ms_p50": pct(latency(before), 0.5),
                        "one_way_ms_p90": pct(latency(before), 0.9),
                        "received_before_fault": len(before),
                        "received_after_fault": len(after),
                    }
                if any(r.get("path", "").startswith("via:") for r in rows if r["ev"] == "rx" and {r["node"], r["remote"]} == {x, y}):
                    for node, remote in ((x, y), (y, x)):
                        merged = first_unique(deliveries(rows, node, remote, start=fault - 5000, end=end))
                        times = [r["t"] for r in merged] + [end]
                        g = [b - a for a, b in zip(times, times[1:])]
                        row[f"{remote}->{node} any_path_max_silence_around_fault_ms"] = round(max(g), 1) if g else None
                pairs[f"{x}-{y}"] = row
        errors = Counter((r["node"], r["target"], r["relay"], r["code"]) for r in rows
                         if r["ev"] == "attempt_error" and r["t"] < fault)
        stats = [r for r in rows if r["ev"] == "relay_stats"]
        out[path.stem] = {
            "kinds": case["kinds"],
            "pairs": pairs,
            "attempt_errors_before_fault": {"|".join(map(str, k)): v for k, v in errors.items()},
            "relay_stats_before_fault": next((r for r in reversed(stats) if r["t"] < fault), None),
        }
    return out


def heartbeat(directory: Path) -> dict:
    path = directory / "heartbeat" / "run.jsonl"
    if not path.exists():
        return {}
    rows = load(path)
    marks = [r for r in rows if r["node"] == "lab" and r["ev"] in ("phase", "fault", "end")]
    phases = []
    for mark, nxt in zip(marks, marks[1:]):
        if mark["ev"] != "phase" or mark.get("condition") == "steady":
            continue
        row = {"condition": mark["condition"]}
        for node, remote in (("a", "b"), ("b", "a")):
            rx = deliveries(rows, node, remote, mark["t"], nxt["t"])
            g = gaps(rx)
            row[f"{remote}->{node}"] = {
                "received": len(rx),
                "one_way_ms_p50": pct(latency(rx), 0.5),
                "one_way_ms_p99": pct(latency(rx), 0.99),
                "one_way_ms_max": round(max(latency(rx)), 1) if rx else None,
                "gap_ms_max": round(max(g), 1) if g else None,
                "false_losses_gap_over_ms": {str(limit): sum(1 for x in g if x > limit) for limit in (1000, 1500, 2000)},
            }
        phases.append(row)
    faults = []
    downs = [r for r in rows if r["ev"] == "fault" and r["what"] == "b link_down"]
    for down in downs:
        up = next(r for r in rows if r["ev"] == "fault" and r["what"] == "b link_up" and r["t"] > down["t"])
        window_end = next((r["t"] for r in marks if r["t"] > up["t"] and r["ev"] in ("phase", "fault", "end")), None)
        row = {"outage_s": down["seconds"]}
        for node, remote in (("a", "b"), ("b", "a")):
            before = deliveries(rows, node, remote, end=down["t"])
            last = before[-1]["t"] if before else None
            after = deliveries(rows, node, remote, up["t"], window_end)
            row[f"{remote}->{node}"] = {
                "detected_after_fault_ms": round(last + LOSS_MS - down["t"], 1) if last else None,
                "first_rx_after_link_up_ms": round(after[0]["t"] - up["t"], 1) if after else None,
            }
        row["closes"] = [{"node": r["node"], "after_down_ms": round(r["t"] - down["t"], 1)}
                         for r in rows if r["ev"] == "close" and down["t"] <= r["t"] < (window_end or 1e30)]
        row["reopens"] = [{"node": r["node"], "after_up_ms": round(r["t"] - up["t"], 1), "remotePort": r.get("remotePort")}
                          for r in rows if r["ev"] == "open" and up["t"] <= r["t"] < (window_end or 1e30)]
        faults.append(row)
    replug = first(rows, ev="fault", what="b replug to another NAT")
    replug_row = None
    if replug:
        end = first(rows, ev="end")["t"]
        replug_row = {
            "rx_a_from_b_after_ms": [round(r["t"] - replug["t"], 1) for r in deliveries(rows, "a", "b", replug["t"], end)][:3],
            "rx_b_from_a_after_ms": [round(r["t"] - replug["t"], 1) for r in deliveries(rows, "b", "a", replug["t"], end)][:3],
            "closes": [{"node": r["node"], "after_ms": round(r["t"] - replug["t"], 1)} for r in rows
                       if r["ev"] == "close" and r["t"] >= replug["t"]],
            "opens": [{"node": r["node"], "after_ms": round(r["t"] - replug["t"], 1)} for r in rows
                      if r["ev"] == "open" and r["t"] >= replug["t"]],
            "network_change": [{"node": r["node"], "after_ms": round(r["t"] - replug["t"], 1)} for r in rows
                               if r["ev"] == "network_change" and r["t"] >= replug["t"]],
        }
    return {"phases": phases, "outages": faults, "replug": replug_row}


def recovery(directory: Path) -> dict:
    out = {}
    for path in sorted((directory / "recovery").glob("*.jsonl")):
        rows = load(path)
        marks = [r for r in rows if r["node"] == "lab" and r["ev"] in ("phase", "fault", "end")]
        events = []
        for mark in marks:
            if mark["ev"] != "fault" or mark["what"] == "b link_down":
                continue
            nxt = next(r["t"] for r in marks if r["t"] > mark["t"])
            row = {"event": mark["what"]}
            for node, remote in (("a", "b"), ("b", "a")):
                rx = deliveries(rows, node, remote, mark["t"], nxt)
                row[f"{remote}->{node} first_rx_ms"] = round(rx[0]["t"] - mark["t"], 1) if rx else None
            events.append(row)
        out[path.stem] = events
    return out


def outsider(directory: Path) -> dict:
    out = {}
    for path in sorted((directory / "outsider").glob("*.jsonl")):
        rows = load(path)
        started = first(rows, ev="outsider_started")["t"]
        wan = first(rows, ev="members_exchanged")["wan"]
        lookup = first(rows, node="o", ev="lookup_done")
        relays = {a for r in rows if r["node"] == "o" and r["ev"] == "lookup_reply" for p in r["peers"] for a in p["relayAddresses"]}
        opens = [r for r in rows if r["node"] == "o" and r["ev"] == "attempt_open"]
        errors = [r for r in rows if r["node"] == "o" and r["ev"] == "attempt_error"]
        counters = first(rows, ev="counters")["nft"]
        packets = {}
        for line in counters.splitlines():
            if "counter packets" in line:
                parts = line.split()
                packets[line.split('"')[1]] = int(parts[parts.index("packets") + 1])
        out[path.stem] = {
            "lookup_found": lookup["found"] if lookup else None,
            "lookup_done_ms": round(lookup["t"] - started, 1) if lookup else None,
            "member_ip_in_lookup": any(a.split(":")[0] in wan.values() for a in relays),
            "connected": {r["target"]: {"ms": round(r["ms"], 1), "learned_member_ip": r["remoteHost"] == wan.get(r["target"])} for r in opens},
            "failed": {r["target"]: {"code": r["code"], "ms": round(r["ms"], 1)} for r in errors},
            "messages_from_members": len([r for r in rows if r["node"] == "o" and r["ev"] == "rx"]),
            "members_firewalled": sorted({r["node"] for r in rows if r["ev"] == "firewalled"}),
            "packets_from_member_ips": packets,
        }
    return out


def rotation(directory: Path) -> dict:
    out = {}
    for path in sorted((directory / "rotation").glob("*.jsonl")):
        rows = load(path)
        case = first(rows, ev="case")
        joined_at = first(rows, ev="join_event")["t"]
        left_at = first(rows, ev="leave_event")["t"]
        end = first(rows, ev="end")["t"]
        tells = [r["t"] - joined_at for r in rows if r["ev"] == "tell" and r["line"] == "roster a,b,c"]
        need = {("a", "c"), ("c", "a"), ("b", "c"), ("c", "b")}
        seen = {}
        for r in rows:
            if r["ev"] == "rx" and r["t"] >= joined_at and (r["node"], r["remote"]) in need:
                seen.setdefault((r["node"], r["remote"]), r["t"])
        mesh = max(seen.values()) - joined_at if len(seen) == len(need) else None
        ab_gaps = []
        for node, remote in (("a", "b"), ("b", "a")):
            times = [r["t"] for r in rows if r["ev"] == "rx" and r["node"] == node and r["remote"] == remote and joined_at <= r["t"] <= end]
            ab_gaps += [b - a for a, b in zip(times, times[1:])]
        counters = first(rows, ev="counters")["nft"]
        packets, octets = {}, {}
        for name, listing in counters.items():
            for line in listing.splitlines():
                if "counter packets" in line:
                    parts = line.split()
                    packets[name] = int(parts[parts.index("packets") + 1])
                    octets[name] = int(parts[parts.index("bytes") + 1])
        out[path.stem] = {
            "policy": case["policy"],
            "skew": case["skew"],
            "mesh_ms_after_first_update": round(mesh, 1) if mesh is not None else None,
            "mesh_ms_after_last_update": round(mesh - max(tells), 1) if mesh is not None else None,
            "ab_closed": any(r["ev"] == "close" and {r["node"], r["remote"]} == {"a", "b"} for r in rows if r["t"] >= joined_at),
            "ab_longest_gap_ms": round(max(ab_gaps), 1) if ab_gaps else None,
            "topic_changes": len([r for r in rows if r["ev"] == "topic_join" and r["t"] >= joined_at]),
            "dht_packets": packets,
            "dht_bytes": octets,
            "window_s": round((end - joined_at) / 1000, 1),
            "leave_s": round((left_at - joined_at) / 1000, 1),
        }
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    result = {"matrix": matrix(args.directory), "relay": relay(args.directory), "heartbeat": heartbeat(args.directory),
              "recovery": recovery(args.directory), "outsider": outsider(args.directory),
              "rotation": rotation(args.directory)}
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
