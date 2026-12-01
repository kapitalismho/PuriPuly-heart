from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
from statistics import median

HERE = Path(__file__).resolve().parent
FORMAT = re.compile(r"<(?:think|/think|context|/context|input|/input|output|/output|\|[^>]+\|)>|```|^\s*(?:Translation|번역)\s*:", re.I)


def dist(values):
    values = sorted(x for x in values if x is not None)
    if not values:
        return None
    return {"n": len(values), "median": round(median(values), 3),
            **({"p95_nearest_rank": round(values[math.ceil(.95 * len(values)) - 1], 3)} if len(values) >= 20 else {}),
            "min": round(values[0], 3), "max": round(values[-1], 3)}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def interval_overlap(rows, outcome):
    event = re.compile(r"slot\s+\S+\s*:\s*id\s+(\d+)\s*\|\s*task\s+(\d+)\s*\|\s*(.+)")
    active, overlap = set(), set()
    # A task can emit several prompt-update logs; only explicit phase transitions count.
    for line in rows:
        if not (m := event.search(line)):
            continue
        slot, task, payload = m.groups()
        key = slot, task
        if "processing task" in payload or "new prompt" in payload:
            active.add(key)
            for other in active:
                if other[0] != slot:
                    overlap.add(tuple(sorted((key, other))))
        if "stop processing" in payload or "stop processing" in line or "release" in line:
            active.discard(key)
    return [{"tasks": pair, "source": outcome} for pair in sorted(overlap)]


def expert_cache(lines):
    result = {"allocations": [], "groups": [], "buckets": [], "large_copy": []}
    for line in lines:
        if (m := re.search(r"MoE cache size =\s*([\d.]+) MiB for ([\d.]+) MiB of host experts", line)):
            result["allocations"].append({"effective_mib": float(m[1]), "host_experts_mib": float(m[2])})
        if (m := re.search(r"(\d+) layers, ([a-z0-9_]+):\s*(\d+) slots \(([\d.]+)%", line)):
            result["groups"].append({"layers": int(m[1]), "tensor_type": m[2], "slots": int(m[3])})
        if (m := re.search(r"llama_moe_cache: ubatch\s*(<=|>)\s*(\d+): hits = (\d+), misses = (\d+)"
                           r"(?: \((\d+) on the CPU\))?, hit rate = ([\d.]+)%, uploaded = ([\d.]+) MiB", line)):
            result["buckets"].append({"ubatch": m[1] + m[2], "hits": int(m[3]), "misses": int(m[4]),
                                      "cpu_misses": int(m[5]) if m[5] is not None else None,
                                      "hit_percent": float(m[6]), "logical_upload_mib": float(m[7])})
        if (m := re.search(r"large batches: (\d+) experts copied from the cache, ([\d.]+) MiB", line)):
            result["large_copy"].append({"experts": int(m[1]), "logical_copy_mib": float(m[2])})
    return result


def summarize(record):
    r = load(record)
    rd = {key: r.get(key) for key in ("track", "build", "profile", "scenario", "status", "error", "reason")}
    rd["cohort"] = r.get("cohort", "extended-prompt")
    rd["arm"] = record.parent.name
    rd["cycles"] = []
    for i, cycle in enumerate(r["cycles"]):
        samples = [json.loads(line) for line in (record.parent / f"{i}.samples.jsonl").read_text().splitlines()]
        phases = {}
        for row in cycle["requests"]:
            phase = row["phase"].split("-")[0] if row["phase"].startswith("pair-") else row["phase"]
            phases.setdefault(phase, []).append(row)
        metrics = {}
        for phase, rows in phases.items():
            native = [row.get("native", {}) for row in rows if not row.get("error")]
            timings = [n.get("timings", {}) or {} for n in native]
            metrics[phase] = {"completed": len(native), "errors": len(rows) - len(native),
                              "wall_ms": dist(row["wall_ms"] for row in rows if not row.get("error")),
                              "queue_ms": dist(row.get("queue_ms") for row in rows),
                              "prompt_ms": dist(t.get("prompt_ms") for t in timings),
                              "decode_ms": dist(t.get("predicted_ms") for t in timings),
                              "prompt_tokens": dist(t.get("prompt_n") for t in timings),
                              "prefix_hit_tokens": dist(t.get("cache_n") for t in timings),
                              "output_tokens": dist(t.get("predicted_n") for t in timings)}
            proposals = [t.get("draft_n") for t in timings if isinstance(t.get("draft_n"), int)]
            accepts = [t.get("draft_n_accepted") for t in timings if isinstance(t.get("draft_n_accepted"), int)]
            if proposals:
                metrics[phase]["draft_proposed"] = sum(proposals)
            if accepts:
                metrics[phase]["draft_accepted"] = sum(accepts)
        cpu = [s for s in samples if "cpu_seconds" in s]
        translation = [x for x in cycle["requests"] if x["phase"] != "prefix"]
        complete = [x for x in translation if not x.get("error")]
        flags = [{"case": x["case"], "phase": x["phase"], "content": x["native"]["content"].strip(),
                  "terminal": x["native"].get("stop_type")}
                 for x in complete if (x["native"].get("stop_type") not in (None, "eos") or
                                       FORMAT.search(x["native"]["content"]) or "�" in x["native"]["content"])]
        log = (record.parent / f"{i}.native.log").read_text(encoding="utf-8").splitlines()
        loaded = next((m for line in log if (m := re.search(
            r"^(\d+)\.(\d+)\.(\d+)\.(\d+) .*: model loaded$", line))), None)
        native_load_ms = sum(int(part) * scale for part, scale in
                             zip(loaded.groups(), (60000, 1000, 1, .001))) if loaded else None
        first_prefix = next(iter(phases.get("prefix", [])), None)
        summary = {"health_ready_ms": cycle.get("health_ready_ms"), "health_checks": len(cycle["health"]),
                   "native_model_loaded_ms": native_load_ms,
                   "first_prefix_wall_ms": first_prefix["wall_ms"] if first_prefix else None,
                   "translation_mixed_phase_wall_ms": dist(x["wall_ms"] for x in complete),
                   "resource_stop": cycle.get("resource_stop"), "native_exit_observed": cycle["owned_exit_observed"],
                   "total_cpu_s_sampled": cpu[-1]["cpu_seconds"] if cpu else None,
                   "cpu_percent_one_core_sampled_span": round(100 * (cpu[-1]["cpu_seconds"] - cpu[0]["cpu_seconds"]) /
                                                              (cpu[-1]["time"] - cpu[0]["time"]), 3) if len(cpu) >= 2 else None,
                   "samples": len(samples), "phases": metrics, "translation_count": len(complete),
                   "flight_ms": dist(b["wall_ms"] for b in cycle["bursts"] if b["phase"].startswith("pair-")),
                   "third_burst": [b for b in cycle["bursts"] if b["phase"] == "queued-third"],
                   "format_or_terminal_flags": flags,
                   "native_overlap": interval_overlap(log, i)}
        if rd["track"] == "26b":
            summary["expert_cache"] = expert_cache(log)

        for name in ("WorkingSetSize", "PrivateUsage", "process_gpu_dedicated_bytes",
                     "process_gpu_shared_bytes", "device_gpu_dedicated_bytes"):
            summary[name + "_sampled_peak"] = max((x[name] for x in samples if x.get(name) is not None), default=None)
        for name in ("system_available_physical_bytes", "system_commit_headroom_bytes"):
            summary[name + "_sampled_min"] = min((x[name] for x in samples if x.get(name) is not None), default=None)
        rd["cycles"].append(summary)
    return rd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs", action="store_true")
    parser.add_argument("--cohort", choices=("default", "extended-prompt"))
    parser.add_argument("arms", nargs="*")
    args = parser.parse_args()
    records = sorted((HERE / "results").glob("*/record.json"))
    if args.cohort:
        records = [path for path in records if load(path).get("cohort", "extended-prompt") == args.cohort]
    if args.arms:
        records = [record for record in records if any(record.parent.name.startswith(arm) for arm in args.arms)]
    if args.outputs:
        for path in records:
            for i, cycle in enumerate(load(path)["cycles"]):
                for row in cycle["requests"]:
                    if row["phase"] != "prefix":
                        print(path.parent.name, i, row["phase"], row["case"], row.get("native", {}).get("content", row.get("error")))
    else:
        print(json.dumps([summarize(path) for path in records], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
