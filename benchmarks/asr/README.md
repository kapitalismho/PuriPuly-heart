# Local CPU and GPU ASR benchmarks

Use this benchmark to separate two questions: **how well a resident recognizer decodes known audio**, and **what happens when speech arrives at conversation pace**. Both use frozen inputs; neither includes translation or the time until a caption becomes visible.

## Workspace and model choices

- [models.json](models.json) pins models, quantizations, runtimes and inference settings. [adapters.py](adapters.py) reuses the application's decoders, integrity checks and shared GPU runtime.
- [inputs/](inputs/) pins audio definitions, independent references, noise parents and replay windows. Keep the entire directory, including the reviewed EdAcc conversation regions, with each frozen study.
- Use separate config, inputs, data, model and result paths. Local media, weights and results are not tracked benchmark definitions; do not overwrite previous evidence or redistribute licensed recordings or reference excerpts.

The adopted GPU comparison is `cohere-q6-k` against `qwen-q6-k`; Nano is `cohere-nano-q8-0`. The registry retains the earlier Cohere Q5/Q8 experiment arms, not additional product choices. Historical CPU comparators remain `granite` (EN), `fun-asr-mlt` (KO) and `fun-asr-nano` (ZH). Granite and Fun-ASR-MLT are benchmark-only models, no longer selectable in the app. Fun-ASR-Nano is a different model and remains the Mandarin CPU choice. The Japanese CPU choice is `kanaria-ja`, the app's Kanaria v1.0 worker with beam width 4; it replaced Japanese Parakeet after the [#614 comparison](https://github.com/kapitalismho/PuriPuly-heart/issues/614#issuecomment-7596269089).

Kanaria uses an INT8 encoder and an FP32 decoder and joiner. Beam width controls how many recognition candidates it keeps, not the model's bit depth.

## Prepare data

Run from the repository root in the locked Windows Python environment. Preparation uses NumPy and SciPy, not PyArrow. Choose a **fresh directory with room for the source archives, extracts and rendered WAVs**; the path below is an example.

```powershell
$B = 'benchmarks/asr'
$R = 'D:/asr-scratch/round-01'
if (Test-Path $R) { throw 'Choose a new round directory to preserve existing evidence.' }
New-Item -ItemType Directory -Path $R
Copy-Item "$B/models.json" "$R/models.json"
Copy-Item "$B/inputs" "$R/inputs" -Recurse
$prep = @('--inputs', "$R/inputs", '--data-root', "$R/data")

uv run --locked python "$B/prepare.py" @prep --language all --report-dir "$R/preparation"
uv run --locked python "$B/prepare.py" @prep --language all --check-only --report-dir "$R/preparation-check"
```

`--language all` covers EN/KO/JA/ZH. `--data-root` is required; the old shared `benchmarks/asr/data` path is rejected. Ordinary preparation renders audio and compares it with the frozen definitions rather than rewriting them. Use `--freeze` only when deliberately creating new definitions before model inference.

`--offline` requires cached pinned sources. `--check-only` reconstructs and validates existing audio and definitions without acquiring missing sources, but **still writes** `preparation-<language>.json` under the required `--report-dir`. Use a new report directory for each check.

### Frozen sources and references

See [sources.json](inputs/sources.json) for pinned downloads, revisions and provenance. Obtain and use each corpus under its published terms.

| Language | Source and reference | License |
| --- | --- | --- |
| EN | EdAcc v1.0 official test; reviewed conversational regions and whole publisher turns | CC BY-SA 4.0 |
| KO | MagicHub ASR-KCSC, unpartitioned; publisher-timed transcripts, first-pass method unspecified | CC BY-NC-ND 4.0 |
| JA | SaSLaW silent paired dialogues for primary; manually corrected Whisper drafts | CC BY-NC 4.0 |
| ZH | MagicData-RAMC official test; human-labeled and proofread on an AI-assisted platform | CC BY-NC-ND 4.0 |

Keep KO/ZH derivative audio local for noncommercial academic evaluation. The current primary manifests contain 120 clean clips per language, balanced across 0.5–2, >2–5 and >5–15 second bins. The same 30 clean parents supply both +15/+5 dB pink-noise sets; five non-speech controls are separate. Compare each noise condition against its paired clean subset, not all 120 clean clips. No public corpus can guarantee absence of training overlap or evaluation bias.

### Prepared application input

After preparing all four languages, a separate mode selects four distinct clean clips per language for application checks:

```powershell
uv run --locked python "$B/prepare.py" @prep --application-inputs "$R/application-inputs.json" --freeze
uv run --locked python "$B/prepare.py" @prep --application-inputs "$R/application-inputs.json" --offline --check-only
```

This mode writes or compares only the explicitly named inventory; it does not require `--report-dir`. It does not launch the app or establish physical capture or recognition quality. Follow the [application verification guide](../../docs/verification.md#speech-recognition-and-translation) to observe an actual capture-owned publication.

## Run

Use a matching [staged ASR worker](../../.github/CONTRIBUTING.md#native-asr-worker-builds), native libraries, headers and runtime inventory. Cohere requires the pinned transcribe.cpp v0.6.0 worker; an engine upgrade also requires fresh transcribe.cpp baseline measurements. `kanaria-ja` uses the [staged Kanaria worker](../../.github/CONTRIBUTING.md#kanaria-asr-worker-builds) with its sibling ONNX Runtime DLL; omit `--worker` to use `build/kanaria_asr_worker/PuriPulyHeartKanariaASRWorker.exe`. It runs without recognition hints.

```powershell
$cell = @('--config', "$R/models.json", '--inputs', "$R/inputs", '--data-root', "$R/data",
          '--model-root', "$R/weights", '--app-model-root', "$R/app-weights",
          '--worker', 'build/asr_worker/PuriPulyHeartASRWorker.exe', '--output', "$R/runs",
          '--model', 'cohere-nano-q8-0')

uv run --locked python "$B/run.py" @cell --mode download --source huggingface
uv run --locked python "$B/run.py" @cell --mode smoke --language en
uv run --locked python "$B/run.py" @cell --mode primary --language en
uv run --locked python "$B/run.py" @cell --mode replay --language en
uv run --locked python "$B/score.py" --results "$R/runs" --output "$R/summary.json"
```

- `--model` is required. Download accepts `huggingface` or `hf_mirror` and does not need audio or a running worker. Explicit files use `--model-root`; app-managed assets use `--app-model-root`, which can point to existing verified installations instead of the isolated example root.
- Inference requires `--language` and explicit `--data-root`. Select a supported pair, such as Nano/`en` or `kanaria-ja`/`ja`. Change the model in `$cell` for another arm; use fresh output paths for repeated runs.
- `smoke` normally decodes three clean clips. `primary` times preloaded PCM to returned recognizer text. `replay` paces clean and +15 dB 120-second windows through the Silero gate, queue and experiment consumer.
- For GPU comparisons, select `cohere-q6-k` or `qwen-q6-k` and use `--device` with the same discovered Vulkan device ID. GPU replay supports `--replay-channels self-peer`, which mirrors one gate to two channels; it is not independent two-source capture or proof of live Peer publication.

Compare candidates serially on the same frozen audio, references, language and input boundaries. The CPU profile is resident model, batch one, two requested inference threads. Cohere uses explicit language, verbatim output and disabled timestamps; preserve each baseline's decoder settings. Configured language is not a detected-language result. Do not extend short utterances to improve automatic language selection.

## Score and interpret

Plain [score.py](score.py) makes no inference or judge calls. It reads completed primary results with matching metadata and includes replay summaries, not smoke scores. It writes to the chosen output path.

Literal scoring is pooled normalized WER for EN and CER for KO/JA/ZH. Normalization uses NFKC and case folding and retains Unicode letters, numbers and marks; it does not rewrite numerals or scripts to make hypotheses match. Failed or blank speech remains in the accuracy denominator. Non-speech output is reported separately, and a failed control is not silence. Timing summaries use eligible completed resident calls, not every accuracy observation; keep startup, failures and missing timing evidence visible. Sampled RAM/VRAM and recognizer timings are not VRChat frame-time or end-to-end caption measurements.

Meaning review is optional and separate from literal scoring. For a complete study, freeze the config, selected inputs, source-only cards, rubric, prompt, expected cells and evaluator settings **before inference**. V1 expects six distinct cells per language across all four languages (24 in total); v2 permits an explicitly declared subset of fully resolved models.

```powershell
uv run --locked python "$B/score.py" --results "$R/runs" --meaning-protocol "$R/protocol.json" --export-blind "$R/review"
uv run --locked python "$B/score.py" --results "$R/runs" --meaning-protocol "$R/protocol.json" --import-review "$R/review" --output "$R/summary-meaning.json"
```

Export needs a new or empty review directory. Before import, supply the external `ratings-A.jsonl`, `ratings-B.jsonl` and corresponding `.header.json` files required by the protocol. These commands do not obtain ratings. Failed/blank output is `no_transcript`; uncertain references remain `unjudgeable` even on exact text; clear exact whole-string matches are `preserved`. Other distinct parent/hypothesis pairs receive two blind judgments; disagreement stays unjudgeable. Separate contexts using the same evaluator are not independent model families or human listening adjudication.

The [accepted #603 decision and final measurements](https://github.com/kapitalismho/PuriPuly-heart/issues/603#issuecomment-7546326585) combine replacement-round EN/JA with expanded-round KO/ZH, not earlier KO/ZH observations. Q6 is the adopted 2B quantization. Only EN/KO among the twelve CPU Auto Nano routes have benchmark quality evidence. The comment distinguishes local evidence from public downloads and records the excluded VRChat validation.

## Retired native-Soniox experiment

The [frozen #373 report](https://github.com/kapitalismho/PuriPuly-heart/blob/d27e1bc555c4925a2f3d3cbe4a00ec1b7a101055/benchmarks/asr/issue373-results.md) and [labels](https://github.com/kapitalismho/PuriPuly-heart/blob/d27e1bc555c4925a2f3d3cbe4a00ec1b7a101055/benchmarks/asr/issue373-references.json) describe the retired native-Soniox speaker experiment, not commands in this benchmark. The [preservation record](../../docs/workspace-cleanup.md) distinguishes its archived inputs from the separate [#441 investigation](https://github.com/kapitalismho/PuriPuly-heart/issues/441).
