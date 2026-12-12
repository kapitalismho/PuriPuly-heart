# Product-area verification

A changed product behavior needs an observation in the running application. Start from the result in question. The areas below are entrypoints, not a suite: caption wrapping can start with manual text; a missing speech caption needs the same utterance followed from capture to its destination.

## Shared entrypoints and evidence

| Question | Where to look | Limit |
| --- | --- | --- |
| Am I exercising the change? | Match the loaded checkout or staged executable to the intended build, and the [CLI](cli.md) host to its settings and instance. | A process ID alone does not establish readiness or which code it loaded. |
| Did the operation take effect? | Compare the [terminal receipt](cli.md#operation-results-and-retries) with [owner state](architecture.md). For persistence, reload the same state in a fresh process. | Admission, saved intent, active resources and a later reload are distinct. |
| Did two stages exchange the result? | Follow the same channel and turn, revision, operation, photo attempt or conversation across the handoff. | Two passing component checks can miss a broken connection. |
| Could the user see or operate it? | Exercise the actual GUI, overlay, game or headset surface in question. | A callback, packet, renderer acknowledgment or GPU readback stops short of that observation. |

Use synthetic inputs and disposable state. A separate `--config` alone does not isolate [runtime roots](../src/puripuly_heart/runtime_layout.py). Account for shared credentials, discovery, provider endpoints, telemetry, clipboard, devices and output destinations. Use only authorized services and clean up only resources you own. [Retained diagnostics](cli.md#retained-diagnostics-and-delivery-health) can identify failures without sharing personal conversations or photos.

**Windows source GUI:** From the checkout run `uv sync --locked --extra dev --extra build`, `pwsh -File scripts/ci/build-flet-dev-client.ps1`, then `uv run --locked python -m puripuly_heart.main run-gui`. The [development client](../scripts/ci/build-flet-dev-client.ps1) supplies custom Flutter controls. Restart for Python changes; rebuild after [wheel](../extensions/puri_scroll/build_wheel.py) or Flutter changes. [Flutter CI](../.github/workflows/flutter-extension.yml) owns the SDK and mounted checks. The installed app uses embedded Python.

### Isolated Windows GUI from an agent

Launch a child from a persistent Python cell, not a named service waiting for a startup log. In a **copy** of the environment set `USERPROFILE` to a fresh temporary `profile`, `APPDATA` and `LOCALAPPDATA` to its `AppData\Roaming` and `AppData\Local`, and `FLET_APP_STORAGE_DATA`, `FLET_APP_STORAGE_CACHE` and `FLET_APP_STORAGE_TEMP` to separate directories inside it. Create those directories and prepare disposable settings at `config` there. Leave the runner's profile alone.

```python
entry = [str(Path(".venv/Scripts/python.exe").resolve()), "-m", "puripuly_heart.main"]
with (profile / "gui.log").open("wb") as log:
    gui = subprocess.Popen([*entry, "--config", str(config), "run-gui"], env=env,
                           stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
client = [*entry, "cli", "--config", str(config)]
```

Within a fixed startup deadline check `gui.poll()` for early exit and run `[*client, "app", "status"]` with `env=env` and a subprocess timeout. Inspect `gui.log` on failure. Observe the Dashboard separately for a visible-window claim. Stop with `[*client, "app", "stop"]` using the same environment and a timeout, then `gui.wait(timeout=15)` before removing temporary state.

For a GUI capture, use the identified app window and an active display. An unlocked session and visible window do not establish that the display is powered on; display-off GPU captures can contain only window chrome or transparent pixels. Check this prerequisite before diagnosing a blank app. Ask the owner to wake the display rather than sending global input or changing power settings.

### Lifecycle and measurements

Interrupt the owner while the relevant work is still pending. Follow the old work through retirement and try a distinct fresh input: silence can mean either stale output was suppressed or recovery broke. Observe live resources before exit when testing cleanup.

For comparisons, hold inputs, environment and configuration constant, name the measured interval and retain failures. Compare the same owner across repetitions when looking for growth. Screenshots and readbacks can change resource use; rendering timestamps are not physical display times.

## Settings and application management

Change a preference through Settings or [application control](cli.md#settings-and-runtime-state). Compare the receipt, saved value and actual resource. For example, a saved provider can survive restart without attaching. Check [account](cli.md#authentication-and-recovery) and [asset readiness](cli.md#readiness) separately. Presets are discoverable through `presets --help`.

For an [OSC setting](vrchat-osc.md), use owned loopback ports and echo the advertised initial value before editing: startup synchronization may otherwise ignore the change. Compare saved state with the wire reply. For a GUI claim such as retaining a draft or a scroll anchor, observe it in the assembled client across the interaction.

## Speech recognition and translation

Feed a known phrase through an owned Self or Peer source. Match audio, final transcript, provider request and translation using [status and events](cli.md#events-and-privacy). On Windows route Self OSC to an owned loopback sink even with saved OSC Off. Peer capture requires consent.

| Input | What it can establish |
| --- | --- |
| [Audio tests](cli.md#peer-capture-and-audio-tests) or a tone from an owned process | Acquisition or voice activity, not recognition quality. After `audio retry`, a new Peer final distinguishes recovery from a source merely reopening. |
| Prepared WAV supplied before composition | The ordinary capture owner, VAD, recognizer and publication path can run without a physical microphone. Injecting a final later bypasses those owners. |
| [Component probes](cli.md#independent-component-checks) | Backend operation in isolation, not conversation routing. |
| [Manual text](cli.md#manual-text) | Self translation and output after recognition. |

For Gemini Transcribe on Self, compare the provider responses with the closed translation turn. Replay two phrases with a short pause, then with a pause beyond the 400 ms merge window. A response such as `? 그렇지` should extend a still-open `날 사랑해` to `날 사랑해? 그렇지`, but start as `그렇지` after closure. A lone mark must not start a turn. Start VOICE between two responses in one turn, then press STOP before the merge window closes. Only final text received since VOICE started should be included. This is a receipt boundary, not a claim about when words were spoken. A component probe alone cannot establish merging or dictation.

For [local models](cli.md#local-speech-recognition), distinguish installed assets, saved selection, the resident worker and the next actual utterance. A rejected switch must preserve the working channel, including a Peer sharing the GPU. Compare the switch receipt and `gpu status` before and after: rejecting a missing target stays `degraded` and names that model as a cause, while the runtime keeps reporting the resident model as ready. A new final on the old model and a successful supported switch test different outcomes. Live hint edits take effect on the next eligible Self utterance, not by merely saving the hint list.

Observe pending installs through completion or cancellation, including whether cancelled capture stays off. Check the batch receipt as well as individual assets. Verified bytes supplied at the transfer boundary exercise staging and integrity, not CDN access. For model comparisons see the [ASR benchmark](../benchmarks/asr/README.md) and [prepared application inputs](../benchmarks/asr/README.md#prepared-application-input). Frozen replay is not live two-party capture, meaning equivalence or game responsiveness.

### SteamVR voice input

From Windows source use the pinned Rust toolchain, x64 Visual Studio C++ tools and Windows SDK. For the [input worker](../scripts/ci/build-voice-input-release.ps1) and standalone probe, prepare the PowerShell environment from the checkout:

```powershell
uv sync --locked --extra build
$env:Path = (Resolve-Path '.venv/Scripts').Path + ';' + $env:Path
$env:LIBCLANG_PATH = (Resolve-Path '.venv/Lib/site-packages/clang/native').Path
$env:CMAKE_POLICY_VERSION_MINIMUM = '3.5'
pwsh -File scripts/ci/build-voice-input-release.ps1 -TargetDir "$env:TEMP\puri-vi"
```

Installed hosts include the worker. With Captions and Photo off, use [voice input](cli.md#voice-input) on an isolated host. For live gestures, focus Steam VRChat, close the dashboard and release both selected-hand buttons first. Follow one session and turn through admission, microphone readiness, release or cancellation and full rearm. Ready means audio can be buffered, not that recognition is connected. Loss of the session or stale input must not submit a command. A fresh command and ordinary phrase distinguish recovery from leaked command audio or stale capture intent.

`voice-input interpret --stdin` starts after recognition. Compare the complete ordered plan, not just the number of operations. Accepted classification does not execute commands. For native handoffs, `voice_command_sink` and `voice_decision_sink` on [runtime composition](../src/puripuly_heart/composition/application_runtime.py) expose outcomes that routine status intentionally omits. Keep transcripts private. Controlled audio, native events or a local provider exercise only the boundaries left intact.

The [standalone gesture probe](../native/overlay/probes/passive_input/Cargo.toml) has a [guided operator session](../native/overlay/probes/passive_input/guided.ps1). Build with `cargo build --locked --manifest-path native/overlay/probes/passive_input/Cargo.toml --target-dir "$env:TEMP\puripuly-passive-input-probe"`. `-Rehearse` samples no VR input. Start live only on the operator's signal. Probe results do not establish app capture or headset audio delivery.

## Captions and output

Send known [manual text](cli.md#manual-text) and inspect content, order, wrapping or clipping at the target. For a stale caption, match the Python revision to the [native submission](../native/overlay/README.md), then observe the display. A Dashboard update is not a headset observation; a loopback [OSC](vrchat-osc.md) packet establishes the payload and order, not game visibility or duration.

For startup or fallback, distinguish the notice, `overlay status`, saved target and first readable new caption. For History, revise a row while reading an older one and observe both text and scroll position.

### SteamVR without a physical headset

SteamVR's built-in **Null Driver** runs the real compositor. Use it to distinguish correct submitted pixels from a missing caption in the compositor's eye mirrors. It does not emulate PICO, streaming, optics or wearer perception. [An example](https://github.com/kapitalismho/PuriPuly-heart/issues/594#issuecomment-7637617094) reproduced missing captions after successful submission.

On Windows with SteamVR installed and registered, use the [native build environment](#steamvr-voice-input). Build the [mirror observer](../native/overlay/examples/null_mirror.rs) and check disposable OpenVR paths and D3D11 marker readback without starting SteamVR:

```powershell
cargo build --locked --release --manifest-path native/overlay/Cargo.toml --example null_mirror --target-dir "$env:TEMP\ovt"
$probe = "$env:TEMP\ovt\release\examples\null_mirror.exe"
uv run --locked --extra dev --extra build python -m scripts.steamvr_null $probe
```

Reserve an idle SteamVR session first. Do not run alongside a headset, VRChat or another experiment. Add `--live` for calibration alone. The [runner](../scripts/steamvr_null.py) uses a temporary registry, config and logs for its children. Inspect **both** eyes in `build/steamvr-null/<run>`: hidden → four colors → reversed colors with black cross → hidden. A missing transition makes the observation inconclusive, not a missing-caption result.

For an experiment, use `with null_headset(probe, quality=0) as vr:` from `scripts.steamvr_null` in a persistent Python session (`probe` is the executable `Path`). Start the isolated app or fixture inside the block with `env={**app_env, **vr.env}`. Call `vr.capture()` for left/right PNGs before input, after one [manual caption](cli.md#manual-text), during silence and after expiry. Stop the app before leaving the block. Compare fresh sessions when varying overlay quality (0 Auto, 1 Low). Keep captures private. Each pair samples the mirrors, not continuous visibility or display timing.

**VR caption motion (Windows):** With `PURIPULY_CAPTION_MOTION` unset, expect smooth movement and Wide Max (3072 pixels across, half-height output with corrected texel aspect). If SteamVR cannot apply the correction, expect H2 (1536 pixels across with square texels) at the same physical size. Compare a lone Self caption, a second speaker joining, both turns being replaced, an interruption while moving, a translation revision, expiry and a clear. Check for continuous survivor movement, gentle entrances, a fade just before a known expiry, immediate removal on explicit clear and no motion after settling.

After a fresh VR launch, check for a blank overlay before the first caption. Compare the first upward push with a repeat at the same headset refresh rate. Wide Max and H2 target at most 60 animation samples per second even on faster headsets. New text, clear, expiry and the final pose need not wait for a regular sample. In the VR probe trace, compare the submission count and successive successful `submission_returned` timestamps during each move, not across idle gaps. A late frame should advance to the current position without a burst of catch-up submissions. These are application submission intervals, not headset display intervals. `readiness_us` includes waiting for the completion notification and is not GPU execution time.

**VR compatibility mode:** Compare the same inputs with the mode on and off. For Wide Max and H2, inspect successful submissions in the VR probe trace. An eligible update followed by silence should get one extra submission of the settled image after about 100 ms, not periodic repeats throughout movement. Simultaneous Self and Peer confirmations share one submission. Interrupt a move and clear before the retry: no stale image may return. Motion does not extend the original 500 ms retry window. Normal mode has no automatic confirmation. Neither mode should keep drawing after settlement.

**Placement on both targets:** Start on an empty panel with Self, then repeat with Peer. The first caption appears immediately in the upper slot. A second turn fills the lower slot without moving the first. Expire either turn: the survivor keeps its slot, even across a translation update, late reading or renderer restart. If only the lower turn remains, the next newer turn pushes it up. Remove the incoming turn during that push: the survivor should finish going up, not reverse or recenter. After clear or full expiry, the next caption starts at the top again.

**Desktop caption motion (Windows):** Use the matching rebuilt Flet client. New cards fade in after the first. Check consecutive pushes, two new occupants, a late reading, expiry and clear. At a known expiry only the expiring card should fade; a clear removes content immediately. In edit mode drag and resize the window; the full background and divider should not travel with the cards. Recovery and size changes must not replay an entrance. The static settings preview is not an animation test.

Both targets use smooth motion. To force the narrower VR output, set `$env:PURIPULY_CAPTION_MOTION = 'h2'` before launch. Remove it with `Remove-Item Env:PURIPULY_CAPTION_MOTION` and restart the child to restore automatic selection.

- **Desktop:** Run `uv run --locked --with pillow --with windows-capture==2.0.1 python scripts/measure_desktop_caption_motion.py visual <fresh-dir>`. The default sequence includes a delayed Japanese guide, a timed expiry and active clear. The longer `--sequence basic-scroll` covers multilingual wrapping, fragments and divider rotation. The [desktop probe](../scripts/measure_desktop_caption_motion.py) captures only the owned window; `timing` can trace the Flet client with PresentMon; `stages` measures Python work. Run these separately. A Python page update is not a displayed Flutter frame.
- **VR:** Build and stage the [Windows native renderer](../native/overlay/README.md#build-and-verification). With the headset connected and an authorized, repeatable VRChat scene running, run the [VR probe](../scripts/measure_vr_caption_motion.py) with `--preflight`, then `--exe <staged-exe>` with `--order wide-h2` and `--order h2-wide`. The probe separates first, repeated and interrupted pushes. Check `effective_output` against `requested_output`: unverified texture size or aspect and unexpected fallback invalidate width comparisons. Repeat with `--mode compatibility` to check bounded retries. Record actual headset refresh, game settings and concurrent GPU workload; inspect the caption in the headset.

VR caption images have hardware-dependent texture limits. Test supported presets first; larger custom calibrations allocate larger images and can fail explicitly at the adapter's limits. Do not interpret an allocation failure as a headset-visibility result. Unset the override to compare the same saved calibration with the production default.

If exceptionally tall rendered text cannot fit the VR scroll images, expect the current captions to take their normal positions immediately rather than continue scrolling. Text must not be dropped or rewritten. Exercise this during motion and after a text revision. After removing or replacing the exceptional text, the next eligible turn should move normally without an extra reset. Fitting text with multiple combining marks must still scroll normally.

**Standalone VR trials:** Stationary and Basic scroll controls are references in the trial executable, not application modes.

For a short VR motion comparison, stage the release `caption_motion_trial` example with the same fonts and DLL. Run `caption_motion_trial --case compare --variant smooth-wide-max --output <fresh-dir>` and repeat with `smooth-bounded` (H2), `scroll` (220 ms Basic control) and `off` (compact stationary control). Use `compare-large` for 1.2. Inspect the first push, mid-flight promotion, rapid replacements, guide and translation updates, then clear and fresh content. Smooth targets at most 60 samples per second. The example exercises drawing and motion, not the application’s startup warm-up, runtime timer, or retry policy.

Offline, run `compare`, `compare-large`, `daily` and `stress`. Compare the settled PNGs with the matched control. The trial checks the requested pose against the source rows and opacity, and the submitted pixels against the premultiplied area average. For both Smooth outputs it also checks an independently rendered full composition at the same pose. Require zero `compact_mismatched_channels` and `matches_original=true` for Smooth. These checks do not independently select the desired trajectory or imply that different resolutions look identical. At Normal / Large, expect 3072×396 / 3072×465 with texel aspect 0.5 for Wide Max or 1536×396 / 1536×465 with square texels for H2.

`daily` is a bilingual meetup with translation arrival, late furigana, two natural eight-second expirations and a fresh caption. `stress` includes pushes 90 ms apart, withdrawal during motion, replacement 80 ms later, a four-change burst and forced clear. `conversation` combines ordinary and interrupted turns. Look for continuous upward travel, no recentering on removal, no stale captions and no missing new text. These are scripted inputs, not live recognition.

For an authorized, isolated, already-running virtual headset only, add `--live` and observe both calibrated mirrors separately. With either Smooth variant, `register` and `register-large` hold fixed travel and opacity samples. `optics` and `optics-large` include a Korean line, bilingual readings at quarter-row offsets, a divider crossing, fade, clear and fresh content. Sample inside each hold; compare stroke contrast and placement in the same eye. Check moving text separately. Record actual mirror and recommended render sizes, runtime version and overlay quality. A driver resolution request is not a measured compositor size. These runs do not qualify a wearer session or prove physical PICO visibility.

Use `--case costs` offline for controlled sampling without readback or real-time waits. Use `daily-costs`, `stress-costs`, `conversation-costs` or `density-costs` for paced live comparisons. Rotate the order and separate the first frame, warm work, discarded draws, successful submissions and idle. Use D3D11 timestamps only with `gpu_status=ok`; they include producer stalls, not OpenVR submission. Compare thread cycles and wall time separately from compositor frame timing. Without a scene application, dropped-frame counters do not measure game drops.

The following qualified operator workflow exercises the Basic scroll reference, not Smooth.

For a single-wearing headset session, obtain a complete, frozen proof-bearing native stage: the `caption_motion_trial` and production renderer executables, bundled fonts and verified OpenVR DLL, the source manifest including the shared Windows build input, tested native runners and logs, raw pixel witnesses, and `checks/quality-proof.json`. Building the example and copying its runtime assets alone is insufficient. Keep the stage's sibling qualification manifest and every referenced evidence file together under the same artifact root, preserving relative paths; copying only the native stage does not preserve a qualified session. The offline pixel comparison also requires Pillow and NumPy in the probe's Python environment.

Run the VR probe with `--rehearsal --trial-exe <staged-trial-exe> --output <fresh-rehearsal-dir>` before asking the wearer to connect. This runs real producer-side graphics checks and matched frame comparisons without initializing OpenVR. Retain the successful rehearsal’s `session.json` command card separately from `report.json`. Only against an already-running, owner-prepared SteamVR session, use the card’s `session_argv`: `--session --trial-exe <same-exe> --prepared <rehearsal-dir> --prepared-sha256 <hash-from-card> --output <fresh-session-dir>`. A changed report, including its pixel verdicts, invalidates the card. Do not regenerate the hash from the report at launch; repeat the offline rehearsal if the card is missing or the evidence changed. Keep the executables and proof artifacts unchanged.

Offline pixel checks distinguish reusing an unchanged image from redrawing the same text for a new arrangement. Reuse at the same pose must be pixel-exact; redraws can differ at anti-aliased glyph edges. Check actual pixels against the source image at an independently expected 220 ms pose, retain redraw differences as diagnostics, and verify content, clipping and placement separately, including an active Self caption with a secondary line. A blank or fully occluded survivor comparison does not establish continuity. This does not replace the wearer's comparison of moving and resting text clarity.

Keep both pictures for each landmark: `<name>.png` is the full 3072-wide composition; `<name>.compact.png` is the texture presented by Basic scroll and its matched trial control. Expect 1536×396 at Normal and 1536×465 at Large, with the same panel position, full bounds and no cropping. The rehearsal checks every submitted frame, including motion between landmarks, against an independent area average of the complete premultiplied composition, including alpha, divider and clear. For these presets each channel must equal the four source bytes summed and divided by four, rounded half up. A successful submission alone does not establish visibility. Compare both eyes during movement, revisions, rest and clear; a virtual mirror cannot establish physical readability.

Use the probe's `--control` commands to pause, repeat, skip or stop while the wearer keeps the headset on. Follow `current.json` and the headset-visible case labels. Record the wearer's observations separately from native success, and retain skipped or unobserved cases in the result. After a scroll settles, verify that native drawing and texture submissions stop; unchanged view bounds alone do not establish idle. The trial's matched `off` images are canonical 3072-wide controls, not the production renderer or a VRAM baseline. Producer pixels establish their pixel boundary, not SteamVR synchronization, final visibility or headset readability. Image-byte totals exclude driver and compositor storage; Windows GPU-memory accounting is a separate process-level measurement, not per-image or whole-system residency evidence. Synthetic trials do not establish application admission, provider latency or Compatibility Mode behavior; use the application paths above for those claims.

For a combined reading-and-motion session, use a stage with the readings case and a matching rebuilt reading-control wheel and Flet client. Bind the native stage, desktop observation and application observation to the same source candidate; an old motion-only stage or a snapshot replay is not evidence for the combined application. Rehearse the `readings` case and its canonical control before wearing. In the headset, follow its separate cues for each reading direction, late arrival, role priority and removal; record readability and moving-versus-resting clarity rather than inferring them from native success. Preserve the pause, repeat and active Stop checks.

Keep the stage’s `checks/context-stock.json` and its complete referenced evidence tree. Alongside the five native pixel-oracle groups, rehearsal verifies a separately built, source-bound ordinary-renderer reference for the frozen Normal `readings` fixture. Both independent renders for each mode must agree over the whole source, both zero-pose outputs and the actual published frame. Compare each mode’s `guide-ready`, `guide-rest`, `overflow`, `overflow-hold` and `cue-removal` captures to **that mode’s submitted pixels**, including repeated attempts. The moving `guide-ready` frame is not a rest frame. Report cross-mode pixel equality and its difference bounds separately; every uncovered paired rest must still match exactly across modes. This establishes correspondence in the measured rendering contexts, not an explanation of driver behavior or a claim about headset stability.

Keep all children and repeats on one hardware adapter during a rehearsal. Record the reference and rehearsal DXGI adapter IDs separately: Windows assigns locally unique IDs, not persistent device identities. Compare the entire scheduled publication history through each covered endpoint and the decoded pixels even when IDs differ across runs. Neither an ID match nor matching pictures establish that the same physical GPU or driver was used.

At the first live title and settled captions, check the reported OpenVR texture size, width in meters, full texture bounds and square texels. Height is derived from these properties. Do not infer the visible rectangle from distances between overlay-coordinate transforms. A valid submission can still be invisible. Confirm the `static / OFF` title and held caption before continuing; stop on an observed blank. For an isolated null-driver comparison, first confirm hidden → two distinct markers → hidden in both compositor mirrors. Compare the same cases and settings against an empty scene and the clear. These samples cannot establish visibility on a physical headset.

For [caption reading aids](readings.md), enable the relevant language in Settings → General and submit a known original with each configured translation target. Observe the Dashboard, History, and the selected overlay separately: a reading on one target does not establish the other target or the original's language. Include an original without detected-language metadata, a source-language change while work is pending, and mixed punctuation/Latin/emoji/jamo. Include Hebrew or Arabic around annotated words and check both visual order and source-only selection/copy. For automatic input, ambiguous Han-only text should remain unresolved rather than inherit a later microphone selection.

Use General → Model management or `models status` to follow the Japanese dictionary. Cancel while it is downloading, retry after a controlled failure, then restart the app on the same disposable state to distinguish installed-data reuse from an in-memory reader. Before testing **Download again**, display a Japanese reading so the reader is actually in use. Exercise cancellation and a controlled replacement failure on disposable data, then retry: the previous dictionary must remain usable after interruption, and successful replacement must work without toggling Japanese. Confirm ordinary captions while data is unavailable and after disabling readings.

For layout, inspect long primary and secondary text, swap/promotion, late reading arrival, clipping, and the return to ordinary geometry when disabled. Include long Peer text with an annotated word near a line boundary, an entirely plain fragment followed by an eligible fragment, and a failed displayed target with another target still pending or ready. Only the displayed eligible content should reserve reading space. Check explicit line breaks, including CR/LF, NEL, and Unicode line/paragraph separators, against the allowed row count. Toggle an unrelated reading language while viewing older annotated History rows: unchanged readings should not disappear or restart their conversion.

Compare feature off/on, cold initialization, and prepared conversion on the same short input; record timing boundaries and separate native pixels from headset readability.

For fixed overlay layout, compare readings off/on at the same size with both one-sided arrangements and with readings on both roles. The window must not grow. Reading-eligible captions cap the main font at 90% of its preset without compounding ordinary width fitting; secondary and reading sizes remain unchanged. Check complete base lines and guide ink at normal and small sizes, including paint overhang. If guides cannot fit after reclaiming padding, the base remains and whole-role readings are omitted, with secondary readings preferred when the roles compete. Include oversized optional reading metadata at the transport boundary: it must not clear an otherwise valid base caption. Observe a genuine local conversion through the application separately from renderer replay, then expire the caption at its original deadline; a delayed or stale result must neither extend that deadline nor revive it.

## Image translation

Offer a fresh synthetic image. The [watcher](../src/puripuly_heart/core/photo/capture.py) establishes acquisition; an offer alone must not upload it. Pull to authorize, match the provider request to the same photo attempt, and observe the headset card for masking, placement and legibility. A recovered renderer can redisplay the attempt without repeating the upload.

[Offline rendering](../native/overlay/README.md#offline-rendering) isolates pixels with supplied images and blocks. It does not exercise authorization, a provider or the headset. For installed fonts or resources, use a disposable stage.

To isolate a [layout hint](../src/puripuly_heart/core/photo/prompt.py), run the same job with and without the block’s optional `layout` field. Keep boxes, source line breaks, translation and `target_language` fixed; omission selects automatic layout. Compare `erased.png` and `composite.png` to distinguish residual source text from a misplaced translation.

## Chatbot

Ask Puri for a concrete caption change. Compare the proposal, approval, terminal tool result and effective setting, then send text to that surface. Declining a proposal is different from cancelling after commit. For support uploads, distinguish consent, local receiver acceptance and visible receipt; a failed receipt must not cause a second accepted upload.

[Isolated Broker and Relay setup](../services/agent-relay/README.md#local-development) separates installation authentication from the response stream. Health checks show reachability. For [installation-proof cutover](https://github.com/kapitalismho/PuriPuly-heart/blob/817040b5db430fb048cd15e8e7a58782b1203236/audits/issue-567/migration.md), a fresh new-key proof after restart, not an existing bearer, establishes continuity; the old key must stay rejected.

The [chatbot benchmark](../benchmarks/chatbot/README.md) separates controlled wiring, live quality and owner calibration. Select the measured provider on the isolated Relay, not the simulated user or judge. Preserve failed and missing runs. For fallback, inject failures in ordinary chain mode rather than consuming real allowances. Follow the same turn across continuations and interruptions: a completed action must not repeat. Benchmark-only routing cannot establish production fallback.

### Relay deployment

[Deployment](../services/agent-relay/README.md#deployment) and [migration checks](../services/agent-relay/operations/prepare-deployment.mjs) concern the serving Worker and its bound D1, not just Actions variables. For migration 0009, serialize all changes, including dashboard edits. Migration 0004 and its request slots must already exist. Stop chat on the canonical Worker at 100% traffic and on the candidate, allow at least six minutes to drain, and confirm no live chat leases through the [guarded workflow](../.github/workflows/deploy-agent-relay.yml).

If deployment fails after migration, keep chat stopped and roll forward with compatible code, not the old Worker. Verify the stopped deployment before separately authorized enablement. Secret bindings and a rejection smoke do not prove provider access. Persistent fallback controls use `AGENT_MUSE_MODE` (`qualified` or `disabled`) and an authorized code-only deployment, not schema rollback or a dashboard-only edit.

## Build and packaging checks

Source runs can find resources that Setup omits. Trace loaded files to the staged copy via [runtime layout](../src/puripuly_heart/runtime_layout.py) and [release evidence](../tests/release_evidence/). For a GUI renderer, identify the library and observe that same child. For Japanese CPU ASR from source, [build and stage Kanaria](../scripts/ci/build-kanaria-asr-worker-release.ps1) with its sibling ONNX Runtime DLL and install the model separately.

For network claims, inspect the packaged app's actual TLS connection and loaded backend. An edge response may describe a different leg; see the [bounded TLS probe](https://github.com/kapitalismho/PuriPuly-heart/issues/567#issuecomment-7405864865). The [Native Release workflow](../.github/workflows/release-native.yml) is manually dispatched on `dev` for a verified tag and stages a draft. [Publication](../.github/CONTRIBUTING.md#releases) and signed-installation evidence are separate.

## Compose, maintain, report

State what ran, what was observed and where the evidence ends. Distinguish a product failure from missing hardware, access or tooling. Update this map when a new input, prerequisite or observation boundary would change how someone verifies a result. Keep incident reproductions with the issue or regression test, and comparison protocols with their existing benchmark.
