from __future__ import annotations

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE.parent))

PRODUCT_PIN = "2c64b3d208b2853f0d0c2142a6253a50b907698d"
DEFAULT_INPUTS = HERE / "requests-default.json"

from puripuly_heart.config.prompts import get_translation_prompt_template
from puripuly_heart.core.local_translation.assets import e4b_gemma_spec, gemma_26b_spec
from puripuly_heart.core.local_translation.runtime_profile import (
    build_gemma_server_command, derive_thread_profile,
)
from puripuly_heart.core.orchestrator.channel_runtime import ContextEntry, _ContextRevision, _ContextTranslation
from puripuly_heart.core.orchestrator.context import ContextResolver
from puripuly_heart.core.orchestrator.translation_request import render_translation_system_prompt
from puripuly_heart.providers.llm.messages import build_translation_user_message

BUILDS = {
    "b11537": "8e2d31e0eb658d0382d3106a61369dff81f0c080",
    "b12774": "171527522610996f5f0acf12334e185156ca8f44",
}
TRACKS = {
    "cpu": ("cpu", "e4b", e4b_gemma_spec()),
    "vulkan": ("vulkan", "e4b", e4b_gemma_spec()),
    "26b": ("vulkan", "gemma26b", gemma_26b_spec()),
}
PROFILES = {
    "cpu": {
        "stock": {}, "cache0": {"--cache-ram": "0"},
        "q8-k": {"--cache-type-k": "q8_0"},
        "fp8": {"--cache-type-k": "f8_e4m3", "--cache-type-v": "f8_e4m3"},
        "mtp-off": {}, "mtp-short": {"--spec-draft-n-max": "2", "--spec-draft-n-min": "1"},
        "threads": {"--threads-batch": "8"},
        "batch": {"--batch-size": "256", "--ubatch-size": "256"},
        "cache0+mtp-off": {"--cache-ram": "0"},
        "cache0+mtp-short": {"--cache-ram": "0", "--spec-draft-n-max": "2", "--spec-draft-n-min": "1"},
    },
    "vulkan": {
        "stock": {}, "cache0": {"--cache-ram": "0"},
        "cache512": {"--cache-ram": "512"},
        "q8": {"--cache-type-k": "q8_0", "--cache-type-v": "q8_0"},
        "batch": {"--batch-size": "256", "--ubatch-size": "256"},
        "serial": {},
        "cache0+q8": {"--cache-ram": "0", "--cache-type-k": "q8_0", "--cache-type-v": "q8_0"},
    },
    "26b": {
        "stock": {}, "cache512": {"--cache-ram": "512"},
        "q8": {"--cache-type-k": "q8_0", "--cache-type-v": "q8_0"},
        "q8-n21-plus1": {"--cache-type-k": "q8_0", "--cache-type-v": "q8_0",
                         "--n-cpu-moe": "21", "--moe-cache-mib": "2135"},
        "moe1792": {"--moe-cache-mib": "1792"},
        "moe1792-share25": {"--moe-cache-mib": "1792", "--moe-cache-cpu-share": "0.25"},
        "batch": {"--batch-size": "256", "--ubatch-size": "256"},
        "serial": {},
    },
}


def args_for(track, profile, *, binary, model_dir, port, slot_dir, device, cores, logical):
    backend, _, spec = TRACKS[track]
    ref = list(build_gemma_server_command(
        executable=binary, install_dir=model_dir,
        backend="cpu" if backend == "cpu" else "gpu", port=port,
        vulkan_device=device, threads_profile=derive_thread_profile(cores, logical),
        slot_save_path=slot_dir, spec=spec,
    ))
    options = PROFILES[track][profile]
    if "mtp-off" in profile:
        i = 0
        while i < len(ref):
            if ref[i].startswith("--spec-"):
                del ref[i:i+2]
            else:
                i += 1
    for flag, value in options.items():
        if flag in ref:
            ref[ref.index(flag) + 1] = value
        else:
            ref.extend((flag, value))
    return ref


def frozen_cases():
    if os.getenv("PURIPULY_HEART_PROMPTS_DIR"):
        raise RuntimeError("default cohort must use the managed package prompt without a directory override")
    rows = json.loads((HERE / "corpus.json").read_text(encoding="utf-8"))
    prompts, cases = {}, {}
    for row in rows:
        if row["source"] == "zh":
            row["source"] = "zh-CN"
        source, target, channel = (row[key] for key in ("source", "target", "channel"))
        key = f"{channel}:{source}-{target}"
        if key not in prompts:
            prompts[key] = render_translation_system_prompt(
                get_translation_prompt_template(), source_language=source,
                target_language=target, input_channel=channel,
            )
        entries = []
        for i, (speaker, text, translated) in enumerate(row["context"]):
            is_same = speaker == channel
            left, right = (source, target) if is_same else (target, source)
            translations = () if right != target else (_ContextTranslation(right, translated, 1),)
            authority = _ContextRevision((0, 0), speaker, {right: 1})
            entries.append(ContextEntry(text, left, right, float(i), speaker,
                                        _translations=translations, _authority=authority))
        context = ContextResolver.render(tuple(entries), target)
        cases[row["id"]] = {**row, "prefix": key, "rendered_context": context,
                            "user_message": build_translation_user_message(text=row["text"], context=context)}
    return {"system_prompts": prompts, "cases": cases,
            "completion": {"stream": False, "temperature": 0.6, "cache_prompt": True},
            "prefix_request": {"user_message": " ", "n_predict": 1}}


if __name__ == "__main__":
    with DEFAULT_INPUTS.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(frozen_cases(), f, ensure_ascii=False, indent=2)
        f.write("\n")
