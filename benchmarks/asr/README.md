# Local CPU and GPU ASR benchmarks

Use this benchmark to separate two questions: **how well a resident recognizer decodes known audio**, and **what happens when speech arrives at conversation pace**. Both use frozen inputs; neither includes translation or the time until a caption becomes visible.

## Workspace and model choices

- [models.json](models.json) pins models, quantizations, runtimes and inference settings. [adapters.py](adapters.py) runs the application's own cutting and recognition through the Rust core's [`recognize`](../../docs/cli.md#recognizing-wav-files) command. Benchmark-only workers decode whole clips directly; when speech has to be cut from a longer recording, they answer the core as a custom recognition server.
- [inputs/](inputs/) pins audio definitions, independent references, noise parents and replay windows. Keep the entire directory, including the reviewed EdAcc conversation regions, with each frozen study.
- Use separate config, inputs, data, model and result paths. Local media, weights and results are not tracked benchmark definitions; do not overwrite previous evidence or redistribute licensed recordings or reference excerpts.

The adopted GPU comparison is `cohere-q6-k` against `qwen-q6-k`; Nano is `cohere-nano-q8-0`. The registry retains the earlier Cohere Q5/Q8 experiment arms, not additional product choices. Historical CPU comparators remain `granite` (EN), `fun-asr-mlt` (KO) and `fun-asr-nano` (ZH). Granite and Fun-ASR-MLT are benchmark-only models, no longer selectable in the app. Fun-ASR-Nano is a different model and remains the Mandarin CPU choice. The Japanese CPU comparison is `parakeet-ja-sherpa204`, the shipped `kanaria-ja`, and `haas-ja-v1.5-int8`. `kanaria-ja` runs the app's shipped Kanaria v1.0 worker with beam width 4; the previous Japanese Parakeet stays as the reference baseline and Haas-ja v1.5 is the candidate.

Kanaria uses an INT8 encoder and an FP32 decoder and joiner. Beam width controls how many recognition candidates it keeps, not the model's bit depth. The Haas profile uses the vendored Haas-ASR `ondevice.onnx` runner with its isolated locked environment. A new out-of-process runtime needs only a registry entry, a small worker script and its own locked environment; [worker_server.py](worker_server.py) provides the shared ready-line, framed PCM16-to-float32 request and JSON-response contract. Workers with recognition hints receive a startup `[{surface, readings}]` hotwords header.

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

Build the core first with `cargo build --locked --release --manifest-path native/core/Cargo.toml -p puripuly-heart-core`; `--core` points at another build. Use a matching [staged ASR worker](../../.github/CONTRIBUTING.md#native-asr-worker-builds), native libraries, headers and runtime inventory. Cohere requires the pinned transcribe.cpp v0.6.0 worker; an engine upgrade also requires fresh transcribe.cpp baseline measurements. `kanaria-ja` uses the [staged Kanaria worker](../../.github/CONTRIBUTING.md#kanaria-asr-worker-builds) with its sibling ONNX Runtime DLL; omit `--worker` to use `build/kanaria_asr_worker/PuriPulyHeartKanariaASRWorker.exe`. Do not pass `--worker` to Kanaria: its profile carries the executable, arguments and beam width 4. Worker-backed Japanese profiles record `hints` metadata and startup hotwords only when `--hint-mode` selects `app` or `reading`.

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
- `smoke` normally decodes three clean clips. `primary` times preloaded PCM to returned recognizer text. `replay` paces clean and +15 dB 120-second windows through the core's voice detection, recognition queue and recognizer.
- `--worker-python` points at an equivalent locked worker environment. `--kanaria-worker` points at an equivalent shipped Kanaria worker executable; `--hint-file` overrides the default reading-aware list for `app` and `reading`.
- `--hint-mode none` sends no hotwords; `app` sends the 41 surface forms as the app would, with a reading only for terms written in kana; `reading` sends the attached reading-aware list. Parakeet's CTC worker has no hint mechanism: only `none` is valid and its sidecar reports hints as unsupported.
- For GPU comparisons, select `cohere-q6-k` or `qwen-q6-k` and use `--device` with the same discovered Vulkan device ID. GPU replay supports `--replay-channels self-peer`, which plays the same window to both channels, each cut by its own rules; it is not independent two-source capture or proof of live Peer publication.

Compare candidates serially on the same frozen audio, references, language and input boundaries. The CPU profile is resident model, batch one, two requested inference threads. Cohere uses explicit language, verbatim output and disabled timestamps; preserve each baseline's decoder settings. Configured language is not a detected-language result. Do not extend short utterances to improve automatic language selection.

### Japanese CPU study on Windows x64

| Profile | Runtime and decoding |
| --- | --- |
| `parakeet-ja-sherpa204` | Shipping Parakeet CTC INT8 artifacts, greedy, isolated sherpa-onnx/core 2.0.4 worker |
| `kanaria-ja` | Shipped native Kanaria v1.0 worker: INT8 encoder, FP32 decoder/joiner, Parapper-ASR Rust/ORT, modified beam search width 4 |
| `haas-ja-v1.5-int8` | Pinned Haas-ja v1.5 INT8 export, vendored Haas-ASR `OnnxTranscriber`, native decoder, isolated Python worker |

All three profiles record worker artifacts, loaded ONNX Runtime binary and API version, activation and runtime fingerprints, worker thread settings and the Python worker build files in their sidecars. The shipped Kanaria worker and product app are not modified by benchmark runs.

Build the pinned shipped Kanaria worker with the Windows x64 MSVC tools, and sync the isolated environments. These commands do not change the product lockfile:

```powershell
pwsh -File scripts/ci/build-kanaria-asr-worker-release.ps1
uv sync --locked --project "$B/sherpa204"
uv sync --locked --project "$B/haas_v15"
```

Use `--kanaria-worker` and `--worker-python` only to point at equivalent builds in different locations. These three profiles recognize canonical PCM directly in `primary`, without service padding, fades or punctuation insertion. Haas-ja v1.5 runs in an isolated Python worker with its vendored runner; its NumPy/BLAS features and decoding are an upper bound on latency for a native integration, not product latency.

For a fresh Japanese round, use `--language ja` in the preparation commands above. **Freeze the quality protocols and take the route snapshot below before study inference.** Run the three primary profiles serially; share one weights folder. Kanaria's pinned artifacts use `--app-model-root`; Parakeet and Haas files use `--model-root` (the same `$R/weights` path works for both when the profiles declare their file roots):

```powershell
$ja = @('--config', "$R/models.json", '--inputs', "$R/inputs", '--data-root', "$R/data",
        '--model-root', "$R/weights", '--app-model-root', "$R/weights")
$primary = @('parakeet-ja-sherpa204', 'kanaria-ja', 'haas-ja-v1.5-int8')
foreach ($model in $primary) {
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
```

Expect three 265-row primary cells (795 inputs). Sidecars include loaded runtime evidence; do not treat a failed runtime fingerprint as a usable worker result.

Japanese Self replay uses the frozen single-speaker `replay-ja-self.json` window, the core's Self cutting and a join that only serves reading and scoring, not the app's continuation timers. Peer replay uses the original two-speaker mix with Peer VAD, SmartTurn and delivery deadlines. Compare clean and +15 dB separately. Inspect each join alongside raw segments and turn timing; replay does not establish actual capture quality or prove every text difference was caused by the cut.

To see a natural mid-turn pause and a separate hard cut without pacing the full window, add one of these range arguments to the replay command:

| Channel | Range arguments | What to inspect |
| --- | --- | --- |
| Peer | `--replay-range 20.448 26.272` | The SmartTurn decision vs fallback, and whether text before and after the pause stays in one segment |
| Peer | `--replay-range 0 10.24` | The clean window's deadline cut and 300 ms rollover overlap; inspect text on both sides |
| Self | `--replay-range 20.448 26.272` | The Self VAD cut and the two finals on the single-speaker track |

Range results have distinct IDs and keep the frozen WAV hash and frame bounds. The Japanese boundary heuristic reports edits only where complete source turns can be attributed to a join; ambiguous joins and partial-turn references do not become edit counts.

### Term-recognition and hint suite

The maintained text fixture is [term-suite-ja.jsonl](inputs/term-suite-ja.jsonl): 80 sentences (40 term groups), four categories, and the 41-entry reading-aware list in [hints-ja-reading.json](inputs/hints-ja-reading.json). Audio is local evidence generated from [term-tts-ja.json](inputs/term-tts-ja.json) and the pinned Irodori-TTS code/checkpoint; do not redistribute it.

```powershell
uv run --locked python "$B/terms.py" cards --output "$R/term-inputs/cards-ja.jsonl"
# Run with the pinned Irodori-TTS environment (commit 671c62b078acc6477662488d12da8e5814029e45), from the repo root:
python "$B/terms.py" audio --checkpoint <snapshot>/model.safetensors --data-root "$R/term-data" --inputs-dir "$R/term-inputs" --report "$R/term-tts.json"
```

`terms.py audio` verifies the pinned checkpoint files, synthesizes the four voices in rotation with seeds `614000 + index`, limits peaks to about 0.89 and writes `term-inputs/ja.jsonl` plus the report. Use `--limit` only for a smoke probe; the maintained study needs all 80 rows. The 200-clip SaSLaW side-effect check uses a clean-only manifest copied from `"$R/inputs/ja.jsonl"` with the original `"$R/data"` audio and the script's default cards:

```powershell
New-Item -ItemType Directory -Force "$R/side-inputs" | Out-Null
Get-Content "$R/inputs/ja.jsonl" | Where-Object { ($_ | ConvertFrom-Json).variant -eq 'clean' } | Set-Content "$R/side-inputs/ja.jsonl" -Encoding utf8
(Get-Content "$R/side-inputs/ja.jsonl").Count  # 200
```

Run the seven term cells and the two side-effect cells serially:

```powershell
$term = @('--config', "$R/models.json", '--inputs', "$R/term-inputs", '--data-root', "$R/term-data",
          '--model-root', "$R/weights", '--app-model-root', "$R/weights", '--output', "$R/term-runs")
foreach ($model in @('parakeet-ja-sherpa204', 'kanaria-ja', 'haas-ja-v1.5-int8')) {
    if ($model -eq 'parakeet-ja-sherpa204') {
        uv run --locked python "$B/run.py" @term --model $model --mode primary --language ja --hint-mode none
    } else {
        foreach ($mode in @('none', 'app', 'reading')) {
            uv run --locked python "$B/run.py" @term --model $model --mode primary --language ja --hint-mode $mode
        }
    }
}
$side = @('--config', "$R/models.json", '--inputs', "$R/side-inputs", '--data-root', "$R/data",
          '--model-root', "$R/weights", '--app-model-root', "$R/weights", '--output', "$R/side-runs")
foreach ($model in @('kanaria-ja', 'haas-ja-v1.5-int8')) {
    uv run --locked python "$B/run.py" @side --model $model --mode primary --language ja --hint-mode reading
}
uv run --locked python "$B/terms.py" score --results "$R/term-runs" --output "$R/term-score.json" `
    --compare ja-parakeet-ja-sherpa204 ja-kanaria-ja-hints-reading `
    --compare ja-kanaria-ja ja-kanaria-ja-hints-reading `
    --compare ja-haas-ja-v1.5-int8 ja-haas-ja-v1.5-int8-hints-reading
uv run --locked python "$B/terms.py" side-effect --baseline "$R/runs" --side "$R/side-runs" --output "$R/side-effect.json"
```

`terms.py score` reports exact, sound-alike and miss counts per profile, hint mode and category, with paired term-group wins/losses, ties and a two-sided exact sign test. `terms.py side-effect` compares the reading-hint clean outputs with the main clean baseline and reports changed rows and any registered surface inserted. Judge only side-effect changed outputs; term sentences use their own cards, including the `〜かな` `。`/`？` acceptance rule.

### Streaming, cloud baseline and long-speech Self pipeline

| Profile | Runtime and decoding |
| --- | --- |
| `haas-ja-v1.5-int8-stream` | The pinned Haas files and worker with `--stream`: upstream `OnnxStreamSession` at the model's default left 70 / chunk 2 / right 8 encoder frames (80 ms frames, 800 ms algorithmic latency), fed in 512-sample pushes |
| `gemini-transcribe-live-1` | Adapter `cloud`: the core's Gemini Transcribe service as the app configures it (ja-JP, `VERBATIM`, automatic activity detection 500/400 ms). Needs `GEMINI_API_KEY`; results include network time and are not deterministic across runs |

In `primary`, the streaming profile streams each clip whole; `native.stream` records step times, compute and `paced_final_latency_ms`, the latency after the last sample on a modeled 1x timeline in which each step starts once its audio has arrived. In `replay` and `long`, the core sends speech while it is spoken and the worker consumes it as it arrives; the end of the segment only finishes the stream. The cloud profile runs every input, including `primary` clips, through [app_pipeline.py](app_pipeline.py) at 1x with 0.5 s of leading and 2 s of trailing digital silence. `--hint-mode app` passes the 41 surfaces as `custom_vocabulary`; `reading` is rejected because the API takes no readings.

[app_pipeline.py](app_pipeline.py) plays each input to the core as Talk: one segment per utterance for local recognizers, one stream for Gemini. The core's conversation then joins sentences the speaker resumed. A **block** is one line of that conversation in its last form, which corresponds to one caption. Translation, microphone, mute, overlay and chatbox are not exercised.

`--mode long` reads `long-<language>.jsonl`. The frozen Japanese fixture holds every isolated lexical SaSLaW turn longer than 15 s from the silent pool (26 turns, 15–37 s) plus the 120 s Self window, clean and +15 dB:

```powershell
uv run --locked python "$B/app_pipeline.py" fixture --source-root "$R/sources-ja" --inputs "$B/inputs" --data-root "$R/data"
foreach ($model in @('kanaria-ja', 'haas-ja-v1.5-int8', 'haas-ja-v1.5-int8-stream', 'gemini-transcribe-live-1')) {
    uv run --locked python "$B/run.py" @ja --model $model --mode long --language ja --inputs "$R/long-inputs" --data-root "$R/data" --output "$R/long-runs"
}
uv run --locked python "$B/app_pipeline.py" score --results "$R/long-runs" --output "$R/long-summary.json"
```

The long summary pools CER over the joined blocks. Per input it counts VAD turns, recognizer outputs, blocks and block sizes, and times the first block from the annotated speech start and the last block from the annotated speech end. Run local profiles serially. A cloud run can overlap with them only if the report says so.

## Score and interpret

Plain [score.py](score.py) makes no inference or judge calls. It reads completed primary results with matching metadata and includes replay summaries, not smoke scores. Literal scoring is pooled normalized WER for EN and CER for KO/JA/ZH. Normalization uses NFKC and case folding and retains Unicode letters, numbers and marks; it does not rewrite numerals or scripts to make hypotheses match. Failed or blank speech remains in the accuracy denominator. Non-speech output is reported separately, and a failed control is not silence. Timing summaries use eligible completed resident calls, not every accuracy observation; keep startup, failures and missing timing evidence visible. Sampled RAM/VRAM and recognizer timings are not VRChat frame-time or end-to-end caption measurements.

### Japanese full-quality profile (protocol v3)

Set `OPENROUTER_API_KEY` in the process environment. The evaluator identity, provider pinning, reasoning effort and token cap are settings data in the protocol template: the active Japanese template uses paid `meta/muse-ember-1.1`, provider `meta` only, `allow_fallbacks: false`, `require_parameters: true`, reasoning effort `max` and a 32,768-token completion cap. Freeze the copied round artifacts and confirm the route **before** inference:

```powershell
Copy-Item "$B/judge" "$R/judge" -Recurse
uv run --locked python "$B/judge.py" freeze --template "$R/judge/protocol-ja.template.json" --output "$R/protocol.json"
uv run --locked python "$B/judge.py" snapshot --protocol "$R/protocol.json" --output "$R/judge-metadata-start.json"
uv run --locked python "$B/judge.py" freeze --template "$R/judge/protocol-term-ja.template.json" --output "$R/protocol-term.json"
uv run --locked python "$B/judge.py" freeze --template "$R/judge/protocol-side-ja.template.json" --output "$R/protocol-side.json"
```

If the Meta route is unavailable or rejects a required parameter, stop and report; do not switch evaluators. A freeze binds the model config, manifests, cards, prompt, rubric, response schema and judge settings by hash; never edit a frozen protocol. When a route disappears, update the template settings and freeze a fresh round.

After the three primary runs and replays, export the blind pack, run the paid judge and score:

```powershell
uv run --locked python "$B/score.py" --results "$R/runs" --meaning-protocol "$R/protocol.json" --export-blind "$R/review"
uv run --locked python "$B/judge.py" run --protocol "$R/protocol.json" --review "$R/review" --cache "$R/judge-cache"
uv run --locked python "$B/score.py" --results "$R/runs" --meaning-protocol "$R/protocol.json" --import-review "$R/review" --judge-cache "$R/judge-cache" --output "$R/summary-quality.json"
```

The v3 template declares only the three Japanese primary cells (`ja-parakeet-ja-sherpa204`, `ja-kanaria-ja`, `ja-haas-ja-v1.5-int8`) and their paired comparisons. Every distinct scoreable reference/context/hypothesis gets two separate blind calls (A/B), **including exact matches**. A/B are repeated judgments by one model, not independent model families or human listening. Meaning and punctuation disagreement and uncertainty stay separate; judge failure is not an ASR `no_transcript`; serve route/provider/model is recorded and checked on every response. Snapshot failure, a wrong served route, exhausted retries or a missing required parameter blocks the run rather than substituting an evaluator.

Term and side-effect protocols use the same settings and paid route. Pack and judge them separately:

```powershell
uv run --locked python "$B/terms.py" pack --protocol "$R/protocol-term.json" --cards "$R/term-inputs/cards-ja.jsonl" --results "$R/term-runs" --review "$R/term-review"
uv run --locked python "$B/judge.py" run --protocol "$R/protocol-term.json" --review "$R/term-review" --cache "$R/term-judge-cache"
uv run --locked python "$B/terms.py" judge-summary --protocol "$R/protocol-term.json" --review "$R/term-review" --cache "$R/term-judge-cache" --output "$R/term-judge-summary.json"
uv run --locked python "$B/terms.py" pack --protocol "$R/protocol-side.json" --cards "$R/inputs/cards-ja.jsonl" --results "$R/side-runs" --changed-against "$R/runs" --review "$R/side-review"
uv run --locked python "$B/judge.py" run --protocol "$R/protocol-side.json" --review "$R/side-review" --cache "$R/side-judge-cache"
```

The judge cache is keyed by protocol, slot, prompt/rubric/schema, reference/context/hypothesis, route and request. Responses record provider, model, usage, finish reason and latency; cache entries from another slot or key are rejected. Keep the original protocol, pack and cache across interruptions. Resume with the same `judge.py run` command (or `--wait-for-reset` for daily quota pauses). Exit `0` means all required judgments succeeded; `3` means pending slots remain; `4` means all slots settled but some judgments failed. Score partial or failed runs to see their gaps; do not present them as complete. Stop and ask the owner before judge spend exceeds US$25. Reports separate the legacy 120, added 80 and combined 200, plus noise, non-speech controls and paired comparisons. For literal-only results, omit the protocol/review/cache arguments; that summary does not establish meaning or punctuation quality.

### Historical external meaning review (v1/v2)

For external ratings, freeze the config, selected inputs, source-only cards, rubric, prompt, expected cells and evaluator settings **before inference**. V1 expects six distinct cells per language across all four languages (24 in total); v2 permits an explicitly declared subset of fully resolved models.

```powershell
uv run --locked python "$B/score.py" --results "$R/runs" --meaning-protocol "$R/protocol.json" --export-blind "$R/review"
uv run --locked python "$B/score.py" --results "$R/runs" --meaning-protocol "$R/protocol.json" --import-review "$R/review" --output "$R/summary-meaning.json"
```

Export needs a new or empty review directory. Before import, supply the external `ratings-A.jsonl`, `ratings-B.jsonl` and corresponding `.header.json` files required by the protocol. These commands do not obtain ratings. Failed/blank output is `no_transcript`; uncertain references remain `unjudgeable` even on exact text; clear exact whole-string matches are `preserved`. Other distinct parent/hypothesis pairs receive two blind judgments; disagreement stays unjudgeable. Separate contexts using the same evaluator are not independent model families or human listening adjudication.

The [accepted #603 decision and final measurements](https://github.com/kapitalismho/PuriPuly-heart/issues/603#issuecomment-7546326585) combine replacement-round EN/JA with expanded-round KO/ZH, not earlier KO/ZH observations. Q6 is the adopted 2B quantization. Only EN/KO among the twelve CPU Auto Nano routes have benchmark quality evidence. The comment distinguishes local evidence from public downloads and records the excluded VRChat validation.

## Retired native-Soniox experiment

The [frozen #373 report](https://github.com/kapitalismho/PuriPuly-heart/blob/d27e1bc555c4925a2f3d3cbe4a00ec1b7a101055/benchmarks/asr/issue373-results.md) and [labels](https://github.com/kapitalismho/PuriPuly-heart/blob/d27e1bc555c4925a2f3d3cbe4a00ec1b7a101055/benchmarks/asr/issue373-references.json) describe the retired native-Soniox speaker experiment, not commands in this benchmark. The [preservation record](https://github.com/kapitalismho/PuriPuly-heart/blob/54e49b56b28ce4ecf1b6ad1b0a10caa522b05412/docs/workspace-cleanup.md) distinguishes its archived inputs from the separate [#441 investigation](https://github.com/kapitalismho/PuriPuly-heart/issues/441).
