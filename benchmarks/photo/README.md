# Photo typesetting benchmark

Use this benchmark to answer four separate questions:

1. How do prompt or schema arms differ on the same photos in parse validity, block counts, hints, tokens, cost and stream timing?
2. Which cases change pixels between two native typesetting builds or settings, and which per-block fields differ?
3. Which changed cases improve, stay equal or regress, under blind or non-blind review?
4. Does the running app's photo owner show the same pixels as the offline renderer for the same cached response?

Run commands from the repository root in the prepared Windows environment with `uv run --no-sync python -m benchmarks.photo ...`. A study always starts from a fresh **round directory** under an ignored local path, such as `build/photo-rounds/round-01`. Never commit or publish a round: it contains private screenshots or paths, private translations and local results. The frozen photo set and its `manifest.json` live outside the repository; ask the owner for the path.

## Round directory

```text
<round>/
  study.json                 frozen resolved arms, pricing, variants and settings
  selection.json             selected photo metadata, local paths, working sizes and focus crops
  selection-summary.json     counts only: total, by set, type and target language
  capture/
    ledger.jsonl             append-only request budget ledger
    summary.json             latest capture invocation summary with ledger spend and unknowns
    arms/<arm>/<case>.json   raw deltas with receive times, sent time, send JPEG digest, usage, model and error code
  parse/
    results.json             events, blocks, parse errors, hints, tokens, cost, timing, pricing and budget per arm and case
    blocks/<arm>.json        renderable PhotoBlock arrays in original image pixels
  render/
    results.json             per case and variant: hashes, blocks, frame timings and block diffs
    <case-index>/original.png
    <case-index>/<slot>.png  one decoded-RGB-distinct composite per slot
    index.html, deck.js, answer.js   only with --blind
  review/
    index.html               non-blind paired review page
    crops/<case>/...         optional working-pixel focus crops
  replay/
    results.json             app-versus-offline pixel parity results
    <case>/app.png, app.json exported offscreen pixels and native metadata
```

`select` refuses an existing round directory. Capture never overwrites raw responses or the ledger. Parse, render, review and replay may be rerun on the same round; each replaces only its own derived stage directory and still checks that the ledger is unchanged. Use a new round for a new study or a different selection.

## Study file

The study file describes selection, capture arms, render variants and optional replay defaults. Relative paths resolve from the study file's directory when `select` freezes the study into the round.

```json
{
  "manifest": "C:/private/puripuly-photo/v1/manifest.json",
  "selection": {
    "sets": ["core"],
    "ids": ["C001", "C002", "C007", "C031"],
    "target_languages": ["ko", "ja", "en", "zh-CN"],
    "focus": {"C031": [100, 80, 900, 720]}
  },
  "pricing": {
    "date": "2026-12-19",
    "currency": "USD",
    "models": {
      "gemini-helium": {
        "source": "https://aistudio.google.com/docs/models/gemini-helium#pricing",
        "input_per_million": 1.50,
        "cached_input_per_million": 0.075,
        "output_per_million": 7.50
      },
      "gpt-6-luna": {
        "source": "https://developers.openai.com/api/docs/models/gpt-6-luna",
        "input_per_million": 0.10,
        "cached_input_per_million": 0.01,
        "cache_write_per_million": 0.125,
        "output_per_million": 0.50
      }
    }
  },
  "arms": {
    "layout-current": {
      "provider": "gemini",
      "model": "gemini-helium",
      "thinking_level": "minimal",
      "media_resolution": "MEDIA_RESOLUTION_ULTRA_HIGH",
      "prompt": {"layout": true, "font": true}
    }
  },
  "variants": {
    "baseline": {
      "renderer": "C:/staged/overlay-old/PuriPulyHeartOverlay.exe",
      "blocks": "layout-current",
      "env": {"PURIPULY_PHOTO_FONT_DIR": "C:/private/photo-fonts"}
    },
    "candidate": {
      "renderer": "C:/staged/overlay-new/PuriPulyHeartOverlay.exe",
      "blocks": "layout-current",
      "model_path": "C:/staged/overlay-new/assets/photo/mbnv4_text_seg.onnx",
      "runtime_path": "C:/staged/overlay-new/onnxruntime.dll"
    }
  },
  "baseline": "candidate",
  "replay": {"variant": "candidate", "cases": ["C001", "C007", "C031"]}
}
```

Selection filters intersect across dimensions and union within one dimension: `sets`, `ids`, `types`, `target_languages` and optional `limit`. Focus crops are `[x0, y0, x1, y1]` in **working-image pixels**: landscape defaults to 1920x1080 and portrait to 1080x1920. The working image preserves the photo's aspect ratio inside that canvas.

Pricing is operator input frozen per study: `select` validates the dated rate table and writes it into `study.json`; the benchmark ships no built-in rates. All rates are USD per million tokens. `date`, `models`, and each model's `input_per_million` and `output_per_million` are required; `currency` defaults to `USD`, `source` is optional, and `cached_input_per_million` and `cache_write_per_million` are optional unless the usage reports those tokens. Gemini's `output_per_million` covers output plus thinking tokens (`thoughtsTokenCount`). The example values are the published rates checked on 2026-12-19 at the listed sources; operators must supply the current published table for their study. Missing rates or usage leave cost unknown, never zero. Historical rounds without `pricing` still parse and report cost as unknown.

Each capture arm names one provider and prompt contract. `prompt.layout` and `prompt.font` select the application's own `render_photo_prompt` / `custom_photo_prompt` options; the benchmark does not copy prompts. Supported providers are `gemini`, `openai`, `luna` (ChatGPT sign-in) and `custom` (OpenAI-compatible server). Gemini arms accept optional `thinking_level` (`minimal`, `low` or `medium`) and `media_resolution` (`MEDIA_RESOLUTION_HIGH` or `MEDIA_RESOLUTION_ULTRA_HIGH`); both are validated before spending and forwarded to the application's `GooglePhotoConnection` request builder. `model` defaults to the app's Gemini primary model (`gemini-helium`). Gemini options on other providers are rejected. A Phase 1 reasoning comparison uses four arms with the same prompt options and photos: `helium-minimal`, `helium-low` and `helium-medium` (`provider: "gemini"`, `model: "gemini-helium"`, `media_resolution: "MEDIA_RESOLUTION_ULTRA_HIGH"`) plus an OpenAI reference (`provider: "openai"`, `model: "gpt-6-luna"`).

For direct `gemini` and `openai` comparisons, `prompt.profile` selects `current` (default), `structured` (principles and examples within the original sections), `design` (fit one faithful translation to the scene and space), or `focus` (design plus priority and grouping cues). The experimental profiles require both layout and font hints. They use the same response schema and do not change the Relay contract. Use separate arms for repeat generations.

Gemini alone also accepts `prompt.profile: "contour"` with layout and font enabled. It replaces `box_2d` with a text-region segmentation mask (3–32 normalized `[x, y]` vertices). Parse records the contour on the bbox event and derives `[ymin, xmin, ymax, xmax]` for the same native renderer. This measures polygon-only geometry, not a replacement for local glyph erasure. Compare with `current` on identical photos.

Credentials normally come from the app's existing settings and secret store (`settings.json` and the app keyring/encrypted store). Capture can instead take paid keys from environment variables by passing `--gemini-key-env NAME` and/or `--openai-key-env NAME`. The option names an environment variable, never the key value. When supplied, a missing, empty or invalid variable name fails closed before spending and never falls back to the app store; key values are never written to the round or printed. A `custom` arm must resolve to explicit `normalized_xyxy`, `normalized_yxyx` or `pixel_xyxy` coordinates; `auto` inference runs without a calibration request.

Each render variant names an executable, a parsed **arm** whose `parse/blocks/<arm>.json` supplies identical blocks, and optional environment overrides. `common.model_path` and `common.runtime_path` can supply defaults for every variant. When omitted, the model defaults to `<renderer-dir>/assets/photo/mbnv4_text_seg.onnx` and the runtime to `<renderer-dir>/onnxruntime.dll` when present. `PURIPULY_PHOTO_FONT_DIR` is resolved relative to the study file.

## Commands

```powershell
$B = 'benchmarks/photo'
$R = 'build/photo-rounds/round-01'

uv run --no-sync python -m benchmarks.photo select --study "$R-study.json" --round $R

uv run --no-sync python -m benchmarks.photo capture --round $R --max-requests 10 `
  --gemini-key-env PURIPULY_PAID_GEMINI_KEY --openai-key-env PURIPULY_PAID_OPENAI_KEY

uv run --no-sync python -m benchmarks.photo parse --round $R

uv run --no-sync python -m benchmarks.photo render --round $R --baseline baseline --workers 4

uv run --no-sync python -m benchmarks.photo review --round $R --baseline baseline --candidate candidate

uv run --no-sync python -m benchmarks.photo review-summary --round $R `
  --judgments "$R-review.json" --output "$R-review-summary.json"

uv run --no-sync python -m benchmarks.photo replay --round $R --variant candidate --count 3
```

### Select inputs

`select` reads the frozen `manifest.json`, selects photos by set, id, type or target language, verifies every selected file's SHA-256 against the manifest and fails on a mismatch or missing file instead of using a changed photo. Command-line filters override study selection filters:

```powershell
uv run --no-sync python -m benchmarks.photo select --manifest "C:/private/puripuly-photo/v1/manifest.json" `
  --round build/photo-rounds/core-10 --set core `
  --id C001 --id C007 --id C031 --limit 10 `
  --focus "C031=100,80,900,720"
```

The command writes `selection.json`, freezes `study.json` with normalized arm options and pricing, writes `selection-summary.json` and prints only counts by set, type and target language, safe to paste into GitHub. Invalid arm options or pricing fail during `select` before the round directory is created.

### Capture once

`--max-requests` is required. Before any send, capture validates arm options and any named key environment variables, computes the missing arm/case requests and refuses the whole invocation if the ledger's existing starts plus missing requests exceed the budget. Each request appends a `start` entry to `capture/ledger.jsonl` and fsyncs it **before** contacting the provider; after the stream ends or fails it appends a `finish` entry with status and error code. Failed and cancelled requests consume budget. A start with no raw file is never retried automatically: the ledger refuses to continue that arm/case. Calling capture again only sends arm/case pairs with no raw file and still obeys the same ledger and limit.

Each selected photo is prepared once per capture with the app's 1280x720 JPEG 85 send geometry; every arm receives the same JPEG bytes and base64. Each raw file records `send_jpeg_sha256` and `send_size`, never the image bytes. When resuming a round, capture recomputes the prepared JPEG and refuses before reserving budget if its digest differs from any existing raw file for that case, so a resumed arm cannot see different image bytes. `parse` also reports round-level `image_consistency` counts (`verified`, `unverified`, `mismatched`) and refuses mismatched arms.

Credentials come from `--gemini-key-env` / `--openai-key-env` when given and from the app store otherwise; specifying an environment variable name never falls back to the store, and an absent or empty variable fails before spending. Raw files contain deltas with monotonic receive times, request-sent time, send JPEG digest, terminal usage, returned model and error code. Tokens, key values, account data and provider response IDs are never written. `capture` prints completed, failed, cancelled, ledger and limit counts plus the ledger `budget` summary (`requests`, `known_spend_usd`, `unknown_requests`, `estimated_spend_usd`, `by_arm`, `max_requests`, `remaining_requests` and `within_budget`); exit code is 1 when any request failed or was cancelled. A started request without a raw file or valid priced usage counts as an unknown request and keeps total estimated spend `null`, never zero.

### Parse saved streams

`parse` sends no provider requests. It replays every captured delta stream through `PhotoBlockParser(google=..., custom=...)`, applies the app's `map_box` coordinate conversion and block filtering, and records per arm/case: parse validity, parse error, events with offsets, final blocks, excluded blocks, hint distribution (`layout`, `font`, `none`), normalized tokens, estimated cost, time to first delta, time to first valid block and terminal time. A valid block is the first block that passes the app's filtering (non-empty source and translation and a mapped box), not merely the first completed JSON object.

Normalized tokens include `input_tokens`, `output_tokens`, `thinking_tokens`, `cached_tokens`, `cache_write_tokens` and `total_tokens`. Gemini `thoughtsTokenCount` is reported as thinking tokens and billed as output; OpenAI/Luna `reasoning_tokens` are reported as thinking tokens but are already inside `output_tokens`, so they are not billed twice. Cached tokens and reported cache-write tokens use their own rates when supplied. Arm summaries report parse counts, `sent_cases`, token totals with `missing_cases`, cost from the frozen pricing (`known_usd`, `cases_known`, `cases_unknown`, `usd`, `usd_per_photo`, `known_usd_per_photo` and per-status counts), timing p50 and p90 (`*_p50`, `*_p90`, with legacy `*_median` keys retained), and hint totals. Timings cover all sent requests, including failed or parse-invalid responses where the measurement exists; per-photo USD averages are `null` whenever any case cost is unknown, while `known_usd` and `known_usd_per_photo` show only priced cases. Top-level parse results add `pricing`, `image_consistency` and the ledger `budget`. Historical rounds without new fields or pricing remain readable: they report unverified image consistency and unknown cost rather than failing or treating unknowns as zero. `parse/blocks/<arm>.json` stores renderable wire blocks with `block_id`, `bbox` in original image pixels, `source`, `translation` and optional `layout`/`font`.

### Render variants

`render` renders the same parsed blocks for every variant with `PuriPulyHeartOverlay.exe --role photo --offline`. It compares composites by decoded RGB pixels, merges pixel-identical composites into groups, and fails if variants produce different working photos (`original.png`). `--workers` parallelizes pixel rendering only.

`render/results.json` records per case and variant:

- composite and erased decoded-RGB `width`, `height` and `sha256`;
- per-block native metadata fields, including `kept`, derived `rendered` (`not kept` when the build does not emit it), `kind`, `font`, `selected_size`, `angle_degrees`, `collision`, `region_overflow`, `typeset_ms`, `erase_ms` and `mask_ms` (all native block fields are retained);
- frame timings (`erased_gpu_ms`, `composition_gpu_ms`, `offline_artifact_wall_ms`, `render_wall_ms`) together with `gpu_timing_valid`;
- a diff against the named `--baseline` (default `study.baseline`) variant listing every differing per-block field, missing block and block-count difference.

`--blind` additionally writes the existing shuffled blind ballot (`index.html`, `deck.js`, `answer.js`) into `render/`. Blind is opt-in; non-blind paired review is the default next step.

Timing is opt-in with `--timing 8` (or another pair count). Timing runs serially after pixel output, alternating baseline/candidate order on every pair. It reports each case's paired difference and median per case, plus the median of per-case paired differences and both variants' medians. `offline_artifact_wall_ms` is the primary paired metric; subprocess wall and GPU timings are included for inspection. Never use parallel workers for timing.

### Review

Default non-blind review generates `review/index.html` from `render/results.json`:

```powershell
uv run --no-sync python -m benchmarks.photo review --round $R `
  --baseline baseline --candidate candidate
```

Only cases whose composite pixels differ between baseline and candidate appear; unchanged cases are counted and not shown. Each changed case shows original, baseline and candidate side by side, optional focus crops in working-image pixels, and full-size links. The reviewer selects `+` improved, `0` equal or `-` regressed and enters a short note. The page saves to the browser and exports a JSON file; `--judgments FILE` preloads saved judgments.

`review-summary` reloads that JSON file together with `render/results.json` and computes counts by set, type and target language: improved, equal, regressed, unreviewed, reviewed and total. A saved judgment file is keyed by the render `run`, baseline and candidate.

Blind summary reads a ballot/results export together with `render/answer.js` and `render/results.json`:

```powershell
uv run --no-sync python -m benchmarks.photo blind-summary "$R-export.json" --round $R
```

It reports each variant's first-place count (including ties), sole first-place count, `no_difference` and `all_poor` separately, and per-case picks with notes. Explicit `--answer` and `--results` paths are also accepted.

### App replay

`replay` runs only when app behavior may be affected. By default it picks three cases (`--count` or repeated `--case`). It replays a cached response through the real `PhotoApplicationOwner` with an offscreen native child and the variant's renderer, environment, model and runtime.

The replay connection yields `PhotoRequestSent`, each captured delta with its captured pacing, and `PhotoStreamCompleted` without contacting a provider. Export happens only after the lifecycle accepts every block, the native child acknowledges the final snapshot block count, the compositor contains the expected block count, and the 100 ms fade wait has elapsed; the exported metadata block count must equal the response block count parsed from the stream (accepted and excluded block counts are reported separately, and replay fails rather than exporting a partial response). The exported `app.png` is compared with the offline render pixels of the same blocks and variant. Results report `identical` or the differing pixel count and `[x0, y0, x1, y1]` bounding box, plus both image sizes when dimensions differ. Replay runs one fresh owner and offscreen child per case.

Every stage after capture (`parse`, `render`, `review`, `review-summary`, `blind-summary`, `replay`) snapshots the ledger before and after, refuses to proceed if it changed, and records `ledger.unchanged: true` in its result. They send zero provider requests.

## Budget handling

- `--max-requests` is mandatory and applies to the round's whole ledger, across invocations.
- A request is reserved and fsynced before its provider connection opens; failed, cancelled and interrupted starts count.
- Preflight validates arm options, named key environment variables and send-JPEG digests before reserving budget, and refuses to start when existing starts plus planned missing requests exceed the limit.
- No stage retries a failed, cancelled or interrupted request automatically. Capture never overwrites a raw response.
- Cost is estimated per request from recorded usage and the study's frozen dated rates; missing rates or usage produce unknown costs. The ledger budget counts every start, reports known spend separately, and never treats unknown requests as zero.
- Same-photo arms receive the same prepared JPEG bytes; resuming a round with changed image bytes is refused before spending.
- Only `capture` may spend money. Typesetting-only studies reuse cached responses and spend no provider requests.

## Staged renderer and fonts

Each variant renderer needs:

- `PuriPulyHeartOverlay.exe` built for Windows (`cargo build --locked --release --manifest-path native/overlay/Cargo.toml --bin PuriPulyHeartOverlay`);
- the segmentation model at `<renderer-dir>/assets/photo/mbnv4_text_seg.onnx` or explicit `model_path`;
- `onnxruntime.dll` beside the executable, via `runtime_path` or default lookup;
- the five bundled faces (`NotoSansCJK-Medium.ttc`, `NotoSans-Medium.ttf`, `NotoSansArabic-Medium.ttf`, `NotoSansDevanagari-Medium.ttf`, `NotoSansThai-Medium.ttf`) under `<renderer-dir>/puripuly_heart/data/fonts/`, plus the rounded faces (`MPLUSRounded1c-Bold.ttf`, `NanumSquareRoundEB.ttf`, `ResourceHanRoundedCN-Bold.ttf`) from `src/puripuly_heart/data/fonts/` for rounded hints;
- bold faces matching `src/puripuly_heart/data/photo-fonts.txt` size and SHA-256, placed under `<renderer-dir>/fonts/photo/` or in the directory named by `PURIPULY_PHOTO_FONT_DIR`.

A missing bold or rounded face silently falls back to the bundled face and is not a failed build. Always inspect `metadata.json` `font` in `render/results.json` to see which face each block actually used. Replay uses the same variant `env` so offline and app font lookup match. Offscreen app replay requires Windows and a D3D11 device.

## Privacy boundaries

- Raw screenshots, usernames, local paths, translations, responses and rounds stay out of the repository, tests and GitHub. Keep rounds under ignored local paths and never publish images; report only counts and types on GitHub.
- `selection-summary.json` and review summaries contain counts only. `selection.json`, raw capture files and render/review artifacts are private local files. Parse arm summaries, cost/timing totals, budget totals and image-consistency counts are counts and public rate-table data only, safe to report.
- Credentials live in the app's existing secret store or in an environment variable named on the capture command line. Only the variable name may be documented; key values, tokens, account data and provider response IDs are never written to the round or printed.
- Raw files and parse results store only the send JPEG digest, never the JPEG bytes or base64. Rounds, screenshots, translations, responses and local paths stay private.
- Tests use synthetic images, synthetic streams and synthetic rate values only; no test contacts a provider. `tests/release_evidence/photo/test_photo_benchmark.py` protects two failures that would otherwise spend money or corrupt a study: the ledger refuses a request beyond its limit, and replay stages send zero provider requests. `tests/release_evidence/photo/test_photo_benchmark_measurement.py` covers option validation before spending, named key environment variables, same-JPEG enforcement, dated pricing inputs, token and cost accounting, p50/p90 timing, first-valid-block timing and ledger unknowns.
- The benchmark is a development tool; it adds no production dependency and changes no typesetting rules or app behavior.
- Headset automation is out of scope. Raw test photos stay with the frozen local data set; test images committed to the repository are synthetic.

## What results establish and do not establish

- **Parse and arm statistics** establish how saved provider streams parsed and how arms differed in blocks, hints, tokens, estimated cost and timing. They do not establish visual quality or which prompt is better. Costs are estimates from recorded usage and operator-supplied published rates, not invoices; unknown usage or rates remain unknown.
- **Offline render diffs** establish which pixels and native block fields changed for the same cached blocks on this Windows renderer. A prompt arm that changes text or boxes is not a typesetting-only comparison; render each arm's blocks as its own variant or compare parse statistics instead.
- **Non-blind review** is an informed regression check. The reviewer sees baseline and candidate identities, so it is not a preference study. Use `--blind` when the question is a preference between designs.
- **Blind ballots** establish relative preference under the shown ballot only; "no difference" and "all poor" are reported separately and are not first-place votes.
- **Timing** establishes paired differences under the measured machine and alternating order. Single-run medians are noisy; `gpu_timing_valid: false` means GPU timing was unavailable.
- **Offline render and offscreen app replay** are not headset observations. App parity on the offscreen child confirms owner, bridge, compositor and export behavior for that environment, not SteamVR presentation, VR tracking, latency, legibility or physical display quality.
- Legacy cached responses may normalize hints differently in newer code; do not use them as pixel-parity evidence for a newer contract.
