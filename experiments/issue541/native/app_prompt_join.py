from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCES = {
    "cpu": ("default-cpu-new-2", "default-vk-new-2", "cpu-b12774-stock.jsonl"),
    "vulkan": ("default-vk-new-2", "default-vk-new-2", "vulkan-b12774-stock-attempt4.jsonl"),
    "26b": ("default-moe-q8-2", "default-moe-q8-2", "26b-b12774-q8.jsonl"),
}


def unique(rows):
    value, = rows
    return value


def token_total(row):
    return row["timings"]["cache_n"] + row["timings"]["prompt_n"]


def joins():
    for track, (self_arm, peer_arm, journal) in SOURCES.items():
        app = [json.loads(line) for line in (HERE.parent / "app" / journal).read_text(encoding="utf-8").splitlines()]
        for channel, arm, case, phase in (("self", self_arm, "ko-en", "serial"),
                                           ("peer", peer_arm, "en-ko", "app-peer-join")):
            record = json.loads((HERE / "results" / arm / "record.json").read_text(encoding="utf-8"))
            cycle, row = unique((c, r) for c in record["cycles"] for r in c["requests"]
                                if (r["phase"], r["case"]) == (phase, case))
            prompt_sha = hashlib.sha256(row["body"]["prompt"].encode()).hexdigest()
            request = unique(r for r in app if r.get("kind") == "native_request" and
                             r.get("phase") == "cycle-0" and r.get("step") == "first" and
                             r.get("path") == "/completion" and r.get("channel") == channel and
                             "n_predict" not in r.get("params", {}))
            response = unique(r for r in app if r.get("kind") == "native_response" and
                              r.get("started") == request["t"] and r.get("turn") == request["turn"])
            result = unique(r for r in app if r.get("kind") == "result" and
                            r.get("utterance") == request["turn"] and r.get("channel") == channel and
                            r.get("step") == "first")
            total = token_total(row["native"])
            assert prompt_sha == request["prompt_sha256"] and total == token_total(response)
            assert {k: v for k, v in row["body"].items() if k != "prompt"} == request["params"]
            assert response["status"] == 200 and response["stop_type"] == row["native"]["stop_type"] == "eos"
            yield {"track": track, "channel": channel, "case": case, "phase": phase,
                   "native_arm": arm, "native_pid": cycle["pid"], "app_journal": f"../app/{journal}",
                   "app_utterance": result["utterance"], "app_parent_turn": request["parent_turn"],
                   "prompt_sha256": prompt_sha, "input_tokens": total,
                   "app_context_chars": request["context_chars"]}


if __name__ == "__main__":
    print(json.dumps(list(joins()), indent=2))
