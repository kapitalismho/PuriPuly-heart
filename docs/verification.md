# Product-area verification

Choose the smallest path through the running app that distinguishes the suspected failure from the next plausible one. The five product areas below are starting points to compose, not a required test matrix. An accepted command, a saved preference, a completed translation and visible text establish different results.

## Shared entrypoints and evidence

| Question | Evidence to collect |
| --- | --- |
| Did the change reach the intended instance? | Identify the checkout or staged executable and the instance. Use the [CLI](cli.md), its `capabilities` and the terminal operation result; inspect effective state at the [resource owner](architecture.md). |
| Did two stages exchange the same result? | Match the channel and turn/revision, operation, photo/attempt, or conversation across them. Prepared input is useful when it enters the changed production path. Unrelated passing component checks cannot establish that connection. |
| Did the user see or interact with it? | Observe the affected GUI, desktop overlay, game, or headset. A packet, callback, renderer acknowledgment, or GPU readback answers a narrower question about delivery or rendering. |

Use synthetic content and disposable state. A separate settings file still shares some defaults: redirect secrets, discovery, provider endpoints, telemetry, clipboard inputs, and output destinations as relevant. [Runtime layout](../src/puripuly_heart/runtime_layout.py) locates those roots; [retained diagnostics](cli.md#retained-diagnostics-and-delivery-health) explain failures without making personal conversations or photos test fixtures.

**Windows source GUI:** From the checkout, run `uv sync --locked --extra dev --extra build`, `pwsh -File scripts/ci/build-flet-dev-client.ps1`, then `uv run --locked python -m puripuly_heart.main run-gui`. The [development client](../scripts/ci/build-flet-dev-client.ps1) includes the project's Flutter controls; reuse it for Python-only changes and restart the host. Rebuild after [wheel](../extensions/puri_scroll/build_wheel.py) or Flutter changes. [Flutter CI](../.github/workflows/flutter-extension.yml) owns the SDK, wheel checks, and mounted tests. The packaged executable instead starts embedded Python.

### Isolated Windows GUI from an agent

Start the GUI as a child of a persistent Python cell, not as a named service waiting for a startup log. Keep the runner's own profile unchanged. In a copy of its environment, set `USERPROFILE` to a new temporary directory, `APPDATA` and `LOCALAPPDATA` to its `AppData\Roaming` and `AppData\Local`, and `FLET_APP_STORAGE_DATA`, `FLET_APP_STORAGE_CACHE` and `FLET_APP_STORAGE_TEMP` to separate directories inside it. Create those directories and prepare disposable settings there for the check.

```python
entry = [str(Path(".venv/Scripts/python.exe").resolve()), "-m", "puripuly_heart.main"]
with (profile / "gui.log").open("wb") as log:
    gui = subprocess.Popen([*entry, "--config", str(config), "run-gui"], env=env,
                           stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
client = [*entry, "cli", "--config", str(config)]
```

The launch cell returns immediately; the child PID is **not** proof of readiness. Within a fixed startup deadline, check `gui.poll()` for early exit and run `[*client, "app", "status"]` with `env=env` and a subprocess timeout. Inspect `gui.log` on failure. Observe the Dashboard separately for a visible-window claim. To finish, run `[*client, "app", "stop"]` with the same environment and a timeout, then `gui.wait(timeout=15)` before removing the disposable state.

For a GUI capture, use the identified app window and an active display. An unlocked session and visible window do not establish that the display is powered on; display-off GPU captures can contain only window chrome or transparent pixels. Check this prerequisite before diagnosing a blank app. Ask the owner to wake the display rather than sending global input or changing power settings.

### Lifecycle and measurements

For interruption or replacement, act while the affected owner is still in the relevant state; stopping after startup completes does not test cancellation during startup. Follow the old operation through retirement, then send a distinct fresh input to distinguish stale output from failed recovery. Observe cleanup before process exit when the claim concerns resources retained by a live owner.

For comparisons, hold input, configuration and environment constant and name the measured boundary. Repeat only enough to distinguish competing explanations. Separate counter runs from screenshots or readbacks that can alter memory use. For retention checks, compare the same owner before and after repeated activity; a quiet retained allocation is not necessarily growth on each visit. Rendering timestamps do not establish when the physical display changed.

## Settings and application management

In an isolated instance, apply a harmless change through Settings or [`settings apply`](cli.md#settings-and-runtime-state). Compare the terminal operation result, saved value and effective state, then restart on the same state. Persistence does not establish provider readiness; inspect [account controls](cli.md#credentials-authorization-and-consent) and model availability separately when relevant.

For an incoming [OSC setting](vrchat-osc.md), use owned loopback ports and echo the advertised initial value before sending the edit; startup synchronization can otherwise ignore it. Compare saved state with the wire reply, not with an assumed VRChat menu state. For a UI control, exercise it in the assembled client: a visible anchor surviving a scroll or tab switch answers a different question from callback counts.

## Speech recognition and translation

Feed a known phrase through an owned source on Self or Peer. Match audio, final transcript, provider request and translation using [status and events](cli.md#events-and-privacy). For recovery, interrupt the affected stage and send a distinct fresh phrase. On Windows, route Self OSC to an owned loopback sink even with saved OSC Off; Peer capture requires consent.

Choose the entrypoint by the suspected loss: [audio tests](cli.md#peer-capture-and-audio-tests) reach input/VAD, [component probes](cli.md#independent-component-checks) isolate a backend, and [manual text](cli.md#manual-text) starts after recognition. A tone from a selected Windows process exercises acquisition, not recognition quality. For recognition comparisons, replay the same recording at the same pace and compare ordered words and first usable text; the [ASR benchmark](../benchmarks/asr/README.md) defines its timing boundaries.

## Captions and output

Submit long known [manual text](cli.md#manual-text) through the changed output path and inspect wrapping, clipping and content at the intended destination. Send a correction or clear it when revision order matters. The same turn can succeed on the Dashboard and fail on the headset. A local [OSC](vrchat-osc.md) packet proves delivery order, not game display duration.

For startup or fallback, distinguish the notice, `overlay status` readiness and the first readable new caption; check that fallback preserves the saved target. For stale content, match the Python revision to the [native renderer](../native/overlay/README.md) submission and then observe the display. For History, revise a row while reading an older one and check both content and scroll position.

**Caption motion experiments (Windows):** In the shell that starts the app, set `$env:PURIPULY_CAPTION_MOTION = 'scroll'` for Basic scroll or `'slide'` for the main-text reference; remove it with `Remove-Item Env:PURIPULY_CAPTION_MOTION` for the production baseline. Restart the app and caption child between variants. No settings edit is needed. Use the same caption size, text scale and language order.

For the 220 ms Basic scroll, watch a lone Self caption joined by another caption, replacement with both slots occupied, and expiry that repositions the survivor. A lone Peer caption stays below; a lone Self caption centers. Only current captions move together; removed captions disappear immediately. Change the arrangement during movement and check continuity toward the new target. Text revisions and translation filling a secondary line must not restart movement. Keep the background and speaker divider stationary. For VR, include fitting overlapping glyphs and compare moving-stroke sharpness with the rest frame. The main-text reference moves only its selected main text. For both, check wrapped text at rest, clear during movement, then send fresh content after idle.

- **Desktop:** Use the [desktop probe](../scripts/measure_desktop_caption_motion.py) with `off`, `slide` and `scroll`, using a fresh output directory for each run. The `scroll` variant selects the Basic scroll sequence; select `--sequence basic-scroll` for matched `off` and `slide` controls. `visual` captures only the owned window; `timing` can trace the Flet client with PresentMon; `stages` measures Python work. Run these separately. Compare the first caption and warmed transition windows, not whole-run average FPS. A Python page update is not a displayed Flutter frame.
- **VR:** Build and stage the [Windows native renderer](../native/overlay/README.md#build-and-verification). With the headset connected and an authorized, repeatable VRChat scene running, run the [VR probe](../scripts/measure_vr_caption_motion.py) with `--preflight`, then `--exe <staged-exe>` in both trial orders. Repeat with `--mode compatibility` to check bounded retries. Record actual headset refresh, game settings and concurrent GPU workload; inspect the caption in the headset. The release-mode `windows_graphics_caption_motion_probe` can compare native draw and readiness costs without SteamVR, using the bundled font and a controlled submission target. It cannot measure OpenVR submission cost, reprojection or headset readability.

VR caption images have hardware-dependent texture limits. Test supported presets first; larger custom calibrations allocate larger images and can fail explicitly at the adapter's limits. Do not interpret an allocation failure as a headset-visibility result. Unset the experimental option to compare the same saved calibration with the baseline.

If exceptionally tall rendered text cannot fit the VR scroll images, expect the current captions to take their normal positions immediately rather than continue scrolling. Text must not be dropped or rewritten. Exercise this during motion and after a text revision; this exceptional handoff is not a seamless continuation of the interrupted scroll. Then remove or replace the exceptional text so a normal surviving caption must change position: that next movement must use the usual 220 ms scroll without an extra stationary reset scene. Fitting text with multiple combining marks must still scroll normally.

**Turn-motion trial preparation:** The same probes have isolated rehearsal paths using the selected renderer mechanism. These synthetic trials do not establish the full application's caption flow. For the desktop, use `basic-scroll-trial visual <fresh-dir>` and the matching Flet development client; `--trial-preset large` changes the rehearsal size. Capture only the owned window.

For a single-wearing headset session, obtain a complete, frozen proof-bearing native stage: the `caption_motion_trial` and production renderer executables, bundled fonts and verified OpenVR DLL, the source manifest including the shared Windows build input, tested native runners and logs, raw pixel witnesses, and `checks/quality-proof.json`. Building the example and copying its runtime assets alone is insufficient. Keep the stage's sibling qualification manifest and every referenced evidence file together under the same artifact root, preserving relative paths; copying only the native stage does not preserve a qualified session. The offline pixel comparison also requires Pillow in the probe's Python environment.

Run the VR probe with `--rehearsal --trial-exe <staged-trial-exe> --output <fresh-rehearsal-dir>` before asking the wearer to connect. This runs real producer-side graphics checks and matched rest comparisons without initializing OpenVR. Then use `--session --trial-exe <same-exe> --prepared <rehearsal-dir> --output <fresh-session-dir>` against an already-running, owner-prepared SteamVR session. The preparation identifies the exact executables and proof artifacts; do not replace them between rehearsal and observation.

Offline pixel checks distinguish reusing an unchanged image from redrawing the same text for a new arrangement. Reuse at the same pose must be pixel-exact; redraws can differ at anti-aliased glyph edges. Check actual pixels against the source image at an independently expected 220 ms pose, retain redraw differences as diagnostics, and verify content, clipping and placement separately, including an active Self caption with a secondary line. A blank or fully occluded survivor comparison does not establish continuity. This does not replace the wearer's comparison of moving and resting text clarity.

Use the probe's `--control` commands to pause, repeat, skip or stop while the wearer keeps the headset on. Follow `current.json` and the headset-visible case labels. Record the wearer's observations separately from native success, and retain skipped or unobserved cases in the result. After a scroll settles, verify that native drawing and texture submissions stop; unchanged view bounds alone do not establish idle. The trial's matched `off` images are canonical 3072-wide controls, not the production renderer or a VRAM baseline. Producer pixels establish their pixel boundary, not SteamVR synchronization, final visibility or headset readability. Image-byte totals exclude driver and compositor storage; Windows GPU-memory accounting is a separate process-level measurement, not per-image or whole-system residency evidence. Synthetic trials do not establish application admission, provider latency or Compatibility Mode behavior; use the application paths above for those claims.

For a combined reading-and-motion session, use a stage with the readings case and a matching rebuilt reading-control wheel and Flet client. Bind the native stage, desktop observation and application observation to the same source candidate; an old motion-only stage or a snapshot replay is not evidence for the combined application. Rehearse the `readings` case and its canonical control before wearing. In the headset, follow its separate cues for each reading direction, late arrival, role priority and removal; record readability and moving-versus-resting clarity rather than inferring them from native success. Preserve the pause, repeat and active Stop checks.

For [caption reading aids](readings.md), enable the relevant language in Settings → General and submit a known original with each configured translation target. Observe the Dashboard, History, and the selected overlay separately: a reading on one target does not establish the other target or the original's language. Include an original without detected-language metadata, a source-language change while work is pending, and mixed punctuation/Latin/emoji/jamo. Include Hebrew or Arabic around annotated words and check both visual order and source-only selection/copy. For automatic input, ambiguous Han-only text should remain unresolved rather than inherit a later microphone selection.

Use General → Model management or `models status` to follow the Japanese dictionary. Cancel while it is downloading, retry after a controlled failure, then restart the app on the same disposable state to distinguish installed-data reuse from an in-memory reader. Before testing **Download again**, display a Japanese reading so the reader is actually in use. Exercise cancellation and a controlled replacement failure on disposable data, then retry: the previous dictionary must remain usable after interruption, and successful replacement must work without toggling Japanese. Confirm ordinary captions while data is unavailable and after disabling readings.

For layout, inspect long primary and secondary text, swap/promotion, late reading arrival, clipping, and the return to ordinary geometry when disabled. Include long Peer text with an annotated word near a line boundary, an entirely plain fragment followed by an eligible fragment, and a failed displayed target with another target still pending or ready. Only the displayed eligible content should reserve reading space. Check explicit line breaks, including CR/LF, NEL, and Unicode line/paragraph separators, against the allowed row count. Toggle an unrelated reading language while viewing older annotated History rows: unchanged readings should not disappear or restart their conversion.

Compare feature off/on, cold initialization, and prepared conversion on the same short input; record timing boundaries and separate native pixels from headset readability.

For fixed overlay layout, compare readings off/on at the same size with both one-sided arrangements and with readings on both roles. The window must not grow. Reading-eligible captions cap the main font at 90% of its preset without compounding ordinary width fitting; secondary and reading sizes remain unchanged. Check complete base lines and guide ink at normal and small sizes, including paint overhang. If guides cannot fit after reclaiming padding, the base remains and whole-role readings are omitted, with secondary readings preferred when the roles compete. Include oversized optional reading metadata at the transport boundary: it must not clear an otherwise valid base caption. Observe a genuine local conversion through the application separately from renderer replay, then expire the caption at its original deadline; a delayed or stale result must neither extend that deadline nor revive it.

## Image translation

Offer a newly captured synthetic image, pull to authorize it, and follow that photo/attempt to the translated headset card. The [watcher](../src/puripuly_heart/core/photo/capture.py) establishes acquisition, the provider request establishes upload, and the headset establishes masking, placement and legibility. An offer alone must not cause upload. For renderer recovery, hold one request across replacement and count submissions for the same attempt.

When only pixels are in question, the [offline renderer](../native/overlay/README.md#offline-rendering) compares supplied images and blocks without a provider or headset. For a provider comparison, reuse the prepared image, language and instructions and inspect the composites, not just parsed boxes. Use a disposable stage when verifying bundled fonts or other installed resources.

## Chatbot

In the Agent tab, ask Puri for a concrete caption change. Compare the proposal with the request, approve it, inspect the terminal tool result and effective setting, then send text to the affected caption surface. Declining before approval is not cancelling after commit; a plausible reply establishes neither result. For support uploads, use a local receiver and disposable profile: distinguish consent, server acceptance and the visible receipt, and ensure receipt failure does not repeat an accepted upload.

The [chatbot benchmark](../benchmarks/chatbot/README.md) separates controlled wiring from live-model quality and calibration. For a service change, use [isolated Broker/Relay setup](../services/agent-relay/README.md#local-development) and match the installation's token exchange to its authenticated stream; health responses prove only reachability.

For installation-proof changes, compare fresh, already-bound and never-bound profiles against the [cutover policy](https://github.com/kapitalismho/PuriPuly-heart/blob/817040b5db430fb048cd15e8e7a58782b1203236/audits/issue-567/migration.md). After interrupted rotation and restart, verify identity, entitlements and credential continuity with a fresh new-key proof, not an existing bearer. Old-key proofs must remain rejected after commit; an old-key-only rollback is not recovery.

## Build and packaging checks

A source checkout can find a DLL, font, model or prompt that an installed app cannot. Use a disposable stage and trace loaded resources to that copy via the [runtime layout](../src/puripuly_heart/runtime_layout.py) and [release evidence checks](../tests/release_evidence/). For a GUI renderer claim, capture the GUI child's stderr, identify its loaded library and observe that same process. For interrupted model downloads or repair, restart on the same disposable state and verify readiness only after integrity validation; preserve live workers and unrelated files.

For network claims, use the packaged app's ordinary CA/proxy path and identify its loaded TLS backend. Observe the negotiated key-exchange group on that connection; a cipher name or crypto wheel version is not evidence of it. An edge response may describe the proxy-to-server leg rather than the app socket; the [bounded Broker TLS probe](https://github.com/kapitalismho/PuriPuly-heart/issues/567#issuecomment-7405864865) describes attribution and privacy limits.

The [Native Release workflow](../.github/workflows/release-native.yml) builds the verified tag and stages a draft; [publication](../.github/CONTRIBUTING.md#releases) is separate. Source execution does not qualify a signed installation.

## Compose, maintain, report

Compose areas only where the change crosses them: a missing speech caption needs one phrase followed to its destination; wrapping can start with manual text; a Puri-driven caption change needs the committed tool effect before its visible result.

Report what ran, what was observed and the next unobserved boundary. Separate a product failure from unavailable hardware, credentials or tooling; do not turn a missing observation into a pass.

Keep this a map, not a regression diary. Update it when reusable entrypoints, prerequisites or evidence boundaries change. Keep issue-specific values, model/version matrices, reproduction steps and measurements with their owning issue, tests or specialist guide. Restoring documented behavior does not need another example; merge a new general lesson into the existing guidance rather than appending its incident.
