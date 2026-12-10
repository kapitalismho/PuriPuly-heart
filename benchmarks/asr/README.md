# Local CPU and GPU ASR benchmarks

Use this benchmark to separate two questions: **how well a resident recognizer decodes known audio**, and **what happens when speech arrives at conversation pace**. Both use frozen inputs; neither includes translation or the time until a caption becomes visible.

## Workspace and model choices

- [models.json](models.json) pins models, quantizations, runtimes and inference settings. [adapters.py](adapters.py) reuses the application's decoders, integrity checks and shared GPU runtime.
- [inputs/](inputs/) pins audio definitions, independent references, noise parents and replay windows. Keep the entire directory, including the reviewed EdAcc conversation regions, with each frozen study.
- Use separate config, inputs, data, model and result paths. Local media, weights and results are not tracked benchmark definitions; do not overwrite previous evidence or redistribute licensed recordings or reference excerpts.

The adopted GPU comparison is `cohere-q6-k` against `qwen-q6-k`; Nano is `cohere-nano-q8-0`. The registry retains the earlier Cohere Q5/Q8 experiment arms, not additional product choices. Historical CPU comparators remain `granite` (EN), `fun-asr-mlt` (KO), `sherpa-ja` (JA) and `fun-asr-nano` (ZH). Granite and Fun-ASR-MLT are benchmark-only models, no longer selectable in the app. Fun-ASR-Nano is a different model and remains the Mandarin CPU choice.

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

Keep KO/ZH derivative audio local for noncommercial academic evaluation. EN/KO/ZH have 120 clean clips each, with 40 in each duration bin. JA preserves its original 120 and adds 80 from the same pinned SaSLaW silent dialogues. The available short-clip pool limits the combined set to **44 / 78 / 78** clips in the 0.5–2 / >2–5 / >5–15 second bins.

Keep the Japanese [selection policy](inputs/selection-policy-ja.json), [frozen selection](inputs/selection-ja.json), [source-only cards](inputs/cards-ja.jsonl) and [exposure audit](inputs/exposure-audit-ja.json) with the input directory. Normal preparation and `--check-only` reproduce the frozen IDs, not a new sample. The audit found no disclosed SaSLaW exposure; it does not rule out undisclosed data, mirrors or text pretraining. The Japanese cards use publisher transcripts and neighboring turns, not independent listening. The original 120-clip definitions are available at commit `9f82d19167b07713584a66550f725ab9f1fb2952`.

Japanese preparation also needs the pinned continuous speaker tracks to verify the complete publisher crop intervals, including their margins. No addition overlaps another selected clip on the shared dialogue clock. The selection record lists the locked legacy exceptions separately.

The original 30 clean parents still supply both +15/+5 dB pink-noise sets per language; five non-speech controls are separate. Japanese has **265 inputs** (200 clean, 60 noisy, 5 controls). Compare each noise condition against its own 30 clean parents, not the full clean set.

### Prepared application input

After preparing all four languages, a separate mode selects four distinct clean clips per language for application checks:

```powershell
uv run --locked python "$B/prepare.py" @prep --application-inputs "$R/application-inputs.json" --freeze
uv run --locked python "$B/prepare.py" @prep --application-inputs "$R/application-inputs.json" --offline --check-only
```

This mode writes or compares only the explicitly named inventory; it does not require `--report-dir`. It does not launch the app or establish physical capture or recognition quality. Follow the [application verification guide](../../docs/verification.md#speech-recognition-and-translation) to observe an actual capture-owned publication.

## Run

Use a matching [staged ASR worker](../../.github/CONTRIBUTING.md#native-asr-worker-builds), native libraries, headers and runtime inventory. Cohere requires the pinned transcribe.cpp v0.6.0 worker; an engine upgrade also requires fresh transcribe.cpp baseline measurements. Keep Japanese Parakeet on its sherpa-onnx runtime.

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
- Inference requires `--language` and explicit `--data-root`. Select a supported pair, such as Nano/`en` or `sherpa-ja`/`ja`. Change the model in `$cell` for another arm; use fresh output paths for repeated runs.
- `smoke` normally decodes three clean clips. `primary` times preloaded PCM to returned recognizer text. `replay` paces clean and +15 dB 120-second windows through the Silero gate, queue and experiment consumer.
- For GPU comparisons, select `cohere-q6-k` or `qwen-q6-k` and use `--device` with the same discovered Vulkan device ID. GPU replay supports `--replay-channels self-peer`, which mirrors one gate to two channels; it is not independent two-source capture or proof of live Peer publication.

Compare candidates serially on the same frozen audio, references, language and input boundaries. The CPU profile is resident model, batch one, two requested inference threads. Cohere uses explicit language, verbatim output and disabled timestamps; preserve each baseline's decoder settings. Configured language is not a detected-language result. Do not extend short utterances to improve automatic language selection.

### Japanese CPU study on Windows x64

| Profile | Runtime and decoding |
| --- | --- |
| `parakeet-ja-sherpa204` | Shipping Parakeet CTC INT8 artifacts, greedy, isolated sherpa-onnx/core 2.0.4 |
| `kanaria-q8-greedy` | Kanaria INT8 encoder, FP32 decoder/joiner, Parapper-ASR Rust/ORT, greedy |
| `kanaria-q8-beam4` | Same Kanaria artifacts, runtime and input conversion, modified beam search at width 4 |
| `haas-ja-v1-int8` | Stock Haas-ja v1.0 INT8 export, NeMo TDT/KDA greedy with 128-bin inputs, isolated sherpa-onnx/core 2.0.4 |
| `sherpa-ja` (control) | Shipping Parakeet export and product sherpa-onnx/core 2.0.3 setup; outside the four primary profiles |

Build the pinned Rust worker with the Windows x64 MSVC tools, and sync the isolated sherpa environment. These commands do not change the product lockfile:

```powershell
Push-Location "$B/kanaria"
cargo build --release --locked --target-dir ../../../build/kanaria-worker
Pop-Location
uv sync --locked --project "$B/sherpa204"
```

Use `--kanaria-worker` and `--sherpa-python` only to point at equivalent builds in different locations. The Kanaria worker calls the pinned Parapper-ASR library directly with ORT 1.24.4; the upstream diagnostic CLI does not support this Kanaria beam configuration. Primary profiles recognize canonical PCM directly, without service padding, fades or punctuation insertion. Sidecars record loaded runtimes, requested and effective threads, artifacts, quantization, full-call latency and separately sampled working set.

For a fresh Japanese round, use `--language ja` in the preparation commands above. **Freeze the quality protocol and take the route snapshot below before study inference.** Run the four profiles serially; share one weights folder for the primary Parakeet and the control:

```powershell
$ja = @('--config', "$R/models.json", '--inputs', "$R/inputs", '--data-root', "$R/data",
        '--model-root', "$R/weights", '--app-model-root', "$R/weights")
$primary = @('parakeet-ja-sherpa204', 'kanaria-q8-greedy', 'kanaria-q8-beam4', 'haas-ja-v1-int8')
foreach ($model in ($primary + 'sherpa-ja')) {
    uv run --locked python "$B/run.py" @ja --model $model --mode download --source huggingface
    if ($LASTEXITCODE) { throw "Download failed: $model" }
}
foreach ($model in $primary) {
    uv run --locked python "$B/run.py" @ja --model $model --mode primary --language ja --output "$R/runs"
    if ($LASTEXITCODE) { throw "Primary run failed: $model" }
    foreach ($channel in @('self', 'peer')) {
        uv run --locked python "$B/run.py" @ja --model $model --mode replay --language ja --replay-channels $channel --output "$R/runs"
        if ($LASTEXITCODE) { throw "Replay failed: $model / $channel" }
    }
}
uv run --locked python "$B/run.py" @ja --model sherpa-ja --mode primary --language ja --output "$R/control"
```

Expect four 265-row primary cells (1,060 inputs), plus the separate control. For the literal control comparison, copy the two cells' primary rows and metadata into a fresh directory and use `score.py --compare ja-sherpa-ja ja-parakeet-ja-sherpa204`. The control can differ in loaded ORT and process topology as well as sherpa version; it is not a pure sherpa timer comparison.

Japanese Self replay uses the frozen single-speaker `replay-ja-self.json` window, production Self VAD settings and the production text merge helper, not the app's continuation timers. Peer replay uses the original two-speaker mix with Peer VAD, SmartTurn and delivery deadlines. Compare clean and +15 dB separately. Inspect each join alongside raw segments and turn timing; replay does not establish actual capture quality or prove every text difference was caused by the cut.

To see a natural mid-turn pause and a separate hard cut without pacing the full window, add one of these range arguments to the replay command:

| Channel | Range arguments | What to inspect |
| --- | --- | --- |
| Peer | `--replay-range 20.448 26.272` | The SmartTurn decision vs fallback, and whether text before and after the pause stays in one segment |
| Peer | `--replay-range 0 10.24` | The clean window's deadline cut and 300 ms rollover overlap; inspect text on both sides |
| Self | `--replay-range 20.448 26.272` | The Self VAD cut and the two finals on the single-speaker track |

Range results have distinct IDs and keep the frozen WAV hash and frame bounds. The Japanese boundary heuristic reports edits only where complete source turns can be attributed to a join; ambiguous joins and partial-turn references do not become edit counts.

## Score and interpret

Plain [score.py](score.py) makes no inference or judge calls. It reads completed primary results with matching metadata and includes replay summaries, not smoke scores. It writes to the chosen output path.

Literal scoring is pooled normalized WER for EN and CER for KO/JA/ZH. Normalization uses NFKC and case folding and retains Unicode letters, numbers and marks; it does not rewrite numerals or scripts to make hypotheses match. Failed or blank speech remains in the accuracy denominator. Non-speech output is reported separately, and a failed control is not silence. Timing summaries use eligible completed resident calls, not every accuracy observation; keep startup, failures and missing timing evidence visible. Sampled RAM/VRAM and recognizer timings are not VRChat frame-time or end-to-end caption measurements.

### Japanese full-quality profile (protocol v3)

Set `OPENROUTER_API_KEY` in the process environment. Freeze the copied round artifacts and confirm the required route **before** the inference commands above:

```powershell
Copy-Item "$B/judge" "$R/judge" -Recurse
uv run --locked python "$B/judge.py" freeze --template "$R/judge/protocol-ja.template.json" --output "$R/protocol.json"
uv run --locked python "$B/judge.py" snapshot --protocol "$R/protocol.json" --output "$R/judge-metadata-start.json"
```

After the four primary runs and replays:

```powershell
uv run --locked python "$B/score.py" --results "$R/runs" --meaning-protocol "$R/protocol.json" --export-blind "$R/review"
uv run --locked python "$B/judge.py" run --protocol "$R/protocol.json" --review "$R/review" --cache "$R/judge-cache"
uv run --locked python "$B/score.py" --results "$R/runs" --meaning-protocol "$R/protocol.json" --import-review "$R/review" --judge-cache "$R/judge-cache" --output "$R/summary-quality.json"
```

The v3 template declares only the four Japanese primary cells. Keep the Parakeet 2.0.3 control out of `$R/runs`. Every distinct scoreable reference/context/hypothesis gets two separate blind calls, **including exact matches**. Both use `meta/muse-ember-1.1:free`, provider `meta` only, reasoning effort `max`, a strict response schema and a 32,768-token cap. There is no fallback. A/B are repeated judgments by one model, not independent model families or human listening. Meaning and punctuation disagreement and uncertainty stay separate; judge failure is not an ASR `no_transcript`.

When quotas interrupt the run, keep the original protocol, pack and cache. Resume with the same `judge.py run` command after the reported reset, or pass `--wait-for-reset` to wait in the runner. If the route is blocked, retain that status rather than substituting an evaluator. Exit `0` means all required judgments succeeded; `3` means pending slots remain; `4` means all slots settled but some judgments failed. Score partial or failed runs to see their gaps; do not present them as complete. Reports separate the legacy 120, added 80 and combined 200, plus noise, non-speech controls and paired Kanaria greedy vs beam 4. For literal-only results, omit the protocol/review/cache arguments; that summary does not establish meaning or punctuation quality.

### Historical external meaning review (v1/v2)

For external ratings, freeze the config, selected inputs, source-only cards, rubric, prompt, expected cells and evaluator settings **before inference**. V1 expects six distinct cells per language across all four languages (24 in total); v2 permits an explicitly declared subset of fully resolved models.

```powershell
uv run --locked python "$B/score.py" --results "$R/runs" --meaning-protocol "$R/protocol.json" --export-blind "$R/review"
uv run --locked python "$B/score.py" --results "$R/runs" --meaning-protocol "$R/protocol.json" --import-review "$R/review" --output "$R/summary-meaning.json"
```

Export needs a new or empty review directory. Before import, supply the external `ratings-A.jsonl`, `ratings-B.jsonl` and corresponding `.header.json` files required by the protocol. These commands do not obtain ratings. Failed/blank output is `no_transcript`; uncertain references remain `unjudgeable` even on exact text; clear exact whole-string matches are `preserved`. Other distinct parent/hypothesis pairs receive two blind judgments; disagreement stays unjudgeable. Separate contexts using the same evaluator are not independent model families or human listening adjudication.

The [accepted #603 decision and final measurements](https://github.com/kapitalismho/PuriPuly-heart/issues/603#issuecomment-7546326585) combine replacement-round EN/JA with expanded-round KO/ZH, not earlier KO/ZH observations. Q6 is the adopted 2B quantization. Only EN/KO among the twelve CPU Auto Nano routes have benchmark quality evidence. The comment distinguishes local evidence from public downloads and records the excluded VRChat validation.

## Retired native-Soniox experiment

The [frozen #373 report](https://github.com/kapitalismho/PuriPuly-heart/blob/d27e1bc555c4925a2f3d3cbe4a00ec1b7a101055/benchmarks/asr/issue373-results.md) and [labels](https://github.com/kapitalismho/PuriPuly-heart/blob/d27e1bc555c4925a2f3d3cbe4a00ec1b7a101055/benchmarks/asr/issue373-references.json) describe the retired native-Soniox speaker experiment, not commands in this benchmark. The [preservation record](../../docs/workspace-cleanup.md) distinguishes its archived inputs from the separate [#441 investigation](https://github.com/kapitalismho/PuriPuly-heart/issues/441).
