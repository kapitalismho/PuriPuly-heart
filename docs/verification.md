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

### Lifecycle and measurements

For interruption or replacement, act while the affected owner is still in the relevant state; stopping after startup completes does not test cancellation during startup. Follow the old operation through retirement, then send a distinct fresh input to distinguish stale output from failed recovery. Observe cleanup before process exit when the claim concerns resources retained by a live owner.

For comparisons, hold input, configuration and environment constant and name the measured boundary. Repeat only enough to distinguish competing explanations. Separate counter runs from screenshots or readbacks that can alter memory use. For retention checks, compare the same owner before and after repeated activity; a quiet retained allocation is not necessarily growth on each visit. Rendering timestamps do not establish when the physical display changed.

## Settings and application management

In an isolated instance, apply a harmless change through Settings or [`settings apply`](cli.md#settings-and-runtime-state). Compare the terminal operation result, saved value and effective state, then restart on the same state. Persistence does not establish provider readiness; inspect [account controls](cli.md#credentials-authorization-and-consent) and model availability separately when relevant.

Discover preset controls with `presets --help`.

For an incoming [OSC setting](vrchat-osc.md), use owned loopback ports and echo the advertised initial value before sending the edit; startup synchronization can otherwise ignore it. Compare saved state with the wire reply, not with an assumed VRChat menu state. For a UI control, exercise it in the assembled client: a visible anchor surviving a scroll or tab switch answers a different question from callback counts.

## Speech recognition and translation

Feed a known phrase through an owned source on Self or Peer. Match audio, final transcript, provider request and translation using [status and events](cli.md#events-and-privacy). For recovery, interrupt the affected stage and send a distinct fresh phrase. On Windows, route Self OSC to an owned loopback sink even with saved OSC Off; Peer capture requires consent.

Choose the entrypoint by the suspected loss: [audio tests](cli.md#peer-capture-and-audio-tests) reach input/VAD, [component probes](cli.md#independent-component-checks) isolate a backend, and [manual text](cli.md#manual-text) starts after recognition. A tone from a selected Windows process exercises acquisition, not recognition quality. For recognition comparisons, replay the same recording at the same pace and compare ordered words and first usable text; the [ASR benchmark](../benchmarks/asr/README.md) defines its timing boundaries.

For local model selection or retirement, compare the ordinary provider choices, saved settings after restart, effective per-channel model and installed assets. Exercise an old saved selection through migration and an unsupported source language through rejection; neither may silently choose a different inference service. When changing a shared GPU model, keep another channel active long enough to establish whether its resident worker and subsequent recognition survive a rejected conflicting request.

A prepared WAV source may replace the physical input before composition while the ordinary capture owner, VAD, turn ledger, recognizer and publication path remain intact. Record that controlled acquisition boundary; it is not microphone or desktop-loopback evidence. Injecting a recognizer result after composition does not establish that the real capture owner permits publication.

For an isolated installation check, supplying previously verified model bytes at the transfer boundary can exercise the stock manifest, staging, checksum, promotion and readiness paths without another large download. Record the requested repository, revision and filename, and distinguish that cached-byte check from remote download or CDN reachability.

For automatic installation, click Talk while the selected GPU model is missing. Follow the pending download through recognition and the button's return to its active state; turning Talk off before completion must prevent a later restart. For a multi-model download, fail the first transfer in a disposable profile and hold the next one while changing the interface language through Settings. The final operation must still identify the failed member, and the shared notice must still report failure; successful models remain installed. The active download's `failed_model_ids` records failures already observed in that batch, independently of refreshed asset availability.

For process-target recovery, make an owned unavailable target available again and use `audio.retry`. Check a fresh transcript through the ordinary Peer owner, not just a successful source reopen. A superseded or cancelled request must not reactivate capture; an admission conflict is not a retryable process-target failure.

For local CPU/GPU model experiments, use `benchmarks/asr/run.py` with separate `--config`, `--worker`, `--inputs`, `--data-root` and `--output` paths to preserve earlier evidence. Keep the worker executable, native libraries, headers and runtime inventory from one build; an engine upgrade requires fresh baseline measurements too. Reuse frozen audio and independent references. A new language needs a corpus-specific preparation path, not just a language flag. Compare configured language separately from any language actually reported by the model.

Preparation and inference require an explicit `--data-root`. Ordinary preparation and `--check-only` reconstruction also require `--report-dir`, because both write preparation evidence; the separate `--application-inputs` mode writes only its explicitly named inventory. Use fresh data and report locations rather than relying on defaults that could refer to an earlier experiment.

Prepare the four-language corpus with `python benchmarks/asr/prepare.py --language all --inputs INPUTS --data-root DATA --report-dir RESULTS/preparation`, replacing the uppercase paths with the chosen input, data and fresh result directories. The current sources are EdAcc official test, ASR-KCSC, SaSLaW silent sessions and MagicData-RAMC official test; exact pins, reference provenance and licenses live in `benchmarks/asr/inputs/sources.json`. EdAcc also requires `edacc-conversation-regions.json`: keep this source-reviewed inventory with frozen inputs. Its primary clips are complete publisher turns inside conversational regions, with no positive overlap with another annotated turn. Use the project's Python 3.14 environment with NumPy and SciPy, and allow space for the source archives and extracts. The default rebuilds and compares frozen definitions; `--freeze` is only for an intentional replacement before inference. After preparation, use `--check-only` with a separate report directory to reconstruct and compare PCM, manifests and source-card inputs without downloading. These are source identity, energy and boundary checks, not listening-based reference correction. Keep noncommercial/no-derivatives crops and noise copies local.

For a frozen application fixture inventory, use `python benchmarks/asr/prepare.py --offline --check-only --application-inputs INVENTORY` with the same input/data roots. Initial intentional creation uses `--freeze`; it does not reselect the primary corpus. The inventory binds four distinct roles per language to primary rows, waveform hashes and the source-energy timing method. These reused clips do not add independent quality observations.

WER/CER measures normalized reference-form error, not meaning equivalence. For the optional AI semantic proxy, freeze source-only meaning cards and a protocol containing manifest/card/rubric/prompt hashes, an `execution.model_config` file/hash binding, expected cells and evaluator settings before inference. Export with `python benchmarks/asr/score.py --results RESULTS/primary --meaning-protocol PROTOCOL --export-blind REVIEW`. Each primary sidecar must match the frozen input and model-configuration hashes. Give each evaluator one `REVIEW/blind.jsonl` item per fresh context, without private bindings, model identity, other hypotheses or scores. Save `ratings-A.jsonl` and `ratings-B.jsonl` with their companion headers, recording the pack/prompt hashes and evaluator identities as exposed. Import with `python benchmarks/asr/score.py --results RESULTS/primary --meaning-protocol PROTOCOL --import-review REVIEW --output RESULTS/summary.json`. Missing, duplicate, unexpected or stale evidence must fail rather than silently reduce the denominator. An empty blind packet still requires two empty rating files and valid headers; it requires no AI calls.

Protocol version 1 retains the complete four-language, six-model-per-language matrix. For a smaller frozen study, use version 2 with only the selected language manifests and exact `expected_cells`; freeze each selected model's fully resolved `run.model_config(...)` entry, including supported languages, files and inference settings, rather than an unresolved catalog alias. Every declared cell and its observations must still be present, and each run must match its frozen model entry and language. For catalog-backed models, the frozen file list must also match the application's actual load paths; stale entries are rejected before loading. A subset protocol does not permit silently omitting failed or unfinished cells.

Meaning accounting first separates failed/blank delivery, then uncertain references, then exact whole-string matches on clear references; other hypotheses require both judgments. Do not use WER/CER normalization as an exact-match shortcut. Disagreements remain unjudgeable, wrong-language output is reported separately, and deduplicated judgments still count every original observation. Continuous replay must retain its source timeline: mix tracks only when their clocks are established, recording the gains. A single-source track is not a fully observed two-party dialogue, and source-original audio need not have a quiet recording environment.

For Vulkan comparisons, pin `--device` to the same discovered device and inspect the activation's actual backend/device. GPU `--mode replay --replay-channels self-peer` submits the same frozen endpoint events to both channels on the shared GPU queue: this is controlled contention, not independent microphone/game capture. Preserve raw native output, app suppression and failed/truncated speech separately; failures remain in the accuracy denominator. CPU/process-tree RAM and sampled worker GPU-memory counters describe the benchmark boundary, not full-app or VRChat cost. Compare promising models in the running app and a comparable VRChat scene before claiming game responsiveness; record unavailable access or measurements explicitly.

**SteamVR voice input (Windows):** For either source build below, use the pinned Rust toolchain, x64 Visual Studio C++ tools and Windows SDK. From the checkout root, prepare the native dependencies in PowerShell:

```powershell
uv sync --locked --extra build
$env:Path = (Resolve-Path '.venv/Scripts').Path + ';' + $env:Path
$env:LIBCLANG_PATH = (Resolve-Path '.venv/Lib/site-packages/clang/native').Path
$env:CMAKE_POLICY_VERSION_MINIMUM = '3.5'
```

For the app, run `pwsh -File scripts/ci/build-voice-input-release.ps1 -TargetDir "$env:TEMP\puri-vi"` to stage the worker in `build/overlay/`. Installed hosts use the packaged worker and need no build. Use an isolated host with Captions and Photo off. Start with `voice-input status`, then run `voice-input set on` and inspect status again. A started process is not evidence of tracked input. With SteamVR unavailable it must not start SteamVR, a renderer, or microphone capture.

With Steam VRChat focused and the dashboard closed, release both selected-hand buttons before starting. Follow one candidate through admission, release or cancellation, and full release. Native admission alone must not report microphone readiness. Change hands with `voice-input set on --hand right`; the old session must no longer supply events. Use `voice-input set off` or stop the host while a turn is outstanding: the turn loses authority without submission and the input child exits. Enabling input is local to the running host; it does not open an always-on microphone or enable Talk. A successfully interpreted native command can change application state through the execution path below.

If the worker stalls during a hold (`turn_timeout`), or events arrive too late (`stale_input`), expect loss rather than release. Run `voice-input set on` again to start a new session, then release both buttons. Waiting for a missing SteamVR runtime does not require restarting the session.

**Buffered voice-command capture:** Use the isolated host and native input setup above. Select the Self recognition provider and source language before the check; prepare any required local model separately. Capture must not download or repair a model, enable Talk, or change saved MuteSync. An explicit interpreted Talk-on request is a separate application operation. Keep captions and translation outputs off or direct them to owned test sinks.

Start with Talk off and a cold provider. Hold a fresh chord, wait for capture Ready, then speak a short known phrase and release. Ready means the microphone can buffer command audio, not that recognition has connected or loaded. Follow the same session/turn through capture readiness, capture end, and its terminal transcript or failure. Release ends microphone use immediately; recognition may finish later. Repeat with a warm Talk microphone. Check that streaming sends during the hold, while a local provider decodes the sealed utterance once after release.

For automated application checks, the `voice_command_sink` argument to `compose_application_runtime` receives typed command outcomes, including transcript text; `voice-input status` exposes command metadata without text. A controlled native-event producer and synthetic audio source can exercise these handoffs without a headset. A local WebSocket peer exercises the streaming adapter, not the external speech service. Record every replaced boundary; actual microphone acquisition, headset interaction, provider recognition, and ordinary conversation delivery require their own observations.

Cancel while held, keep speaking, then release fully and make a fresh command. The cancelled tail and any late recognition result must not become a command or ordinary conversation. Also stop voice input during a hold: losing the input session must restore current ordinary capture intent without submission or an indefinite wait for release. Exercise the six-second cap, a short brush, unavailable microphone/provider, and provider failure after some audio has been sent. None may publish a partial command.

Repeat representative commands with Talk on, muted with MuteSync off, MuteSync-muted, and Talk off. Change Talk or MuteSync while a released command is still processing, then send a distinct ordinary phrase. Check both the command outcome and that ordinary phrase: recovery follows current settings, not the values at press time. Command audio and text must stay out of ordinary translation, Chatbox typing/input, history, and translation context. Keep an ordinary local Self session open for one check so a command cannot pass merely because the test closed the session first.

**Voice-command interpretation (read-only):** On the same isolated host, discover `voice-input interpret --help`. Send plain transcript text through `voice-input interpret --stdin`, not process arguments, a generic query, or manual-text submission. The limit is 512 characters. This reaches the shared interpreter without exercising microphone capture or recognition. With the Python client setup above:

```python
env["PYTHONUTF8"] = "1"
result = subprocess.run(
    [*client, "voice-input", "interpret", "--stdin"],
    input="Turn captions on, then report status.", encoding="utf-8", env=env,
    capture_output=True, timeout=10,
)
```

Inspect both the terminal result and exit code: accepted is 0, rejected or unavailable is 4, and cancelled is 6. Accepted means classified, **not executed**. Compare the complete ordered plan with the intended effects; HTTP 200 and the right number of operations do not establish correct operands or ordering. Exercise one through five surviving requests, corrections and an actual sixth request, aliases and supported languages, repeated effects, ALL exceptions, KEEP versus OFF, Status boundaries, negation, ambiguity and unsupported tails. Classification must leave settings and ordinary conversation/output state unchanged.

Qualify each connection separately with a supported compound request and a whole-request rejection. Use existing verified Gemini or BYOK credentials, and a separately identified existing managed connection; disposable settings alone do not isolate credentials. Classification must not issue, repair or switch accounts. A selected translation model is not proof of an active fallback: enable translation through the CLI, inspect effective readiness and the attached backend, then distinguish active from inactive behavior. A declared Broker policy or authenticated request does not prove deployed managed model access or correct classification.

With controlled provider responses, distinguish transient fallback from terminal rejection, malformed output and certificate failure. Hold transport cleanup after a terminal response; it must not authorize another model. Exhaust the shared attempt deadline and send a fresh command while the old response is late. For native checks, observe `voice_decision_sink` on `compose_application_runtime`: follow the original session/turn through recognition into classification, revoke its epoch or disable the session during inference, and distinguish suppressed stale output from a fresh accepted outcome. An intervening read-only query must not cancel genuine native work. Routine status/events must omit transcript and plan; explicit diagnostic results are a separate boundary. Record simulated transport, native input, audio and recognition boundaries, all failed attempts, and unknown metering rather than treating them as live success or zero cost.

**Native voice-command execution:** Follow one session/epoch/turn from capture Ready and release through `voice_command_sink`, `voice_decision_sink`, and `voice-input status`'s `last_execution`. When an operation ID is present, use the existing operation lookup/wait commands. An admission refusal can instead carry a terminal reason and a null operation ID; no operation was queued. Interpretation acceptance is not application success: inspect the terminal operation, each occurrence, saved revision and independent effective runtime state. Pending means work is outstanding; partial or degraded is not full success. Status observes state at its own ordered boundary and must not enable Captions. The read-only `voice-input interpret --stdin` path does not execute plans.

Use a saved preset, symmetric and directional language changes, explicit runtime states, and ordered Status observations. Check whole-plan rejection with a valid prefix and an unavailable or unconsented later occurrence: no prefix may apply. Without Peer consent, ALL ON may apply permitted controls and continue to a requested Status as partial; a separate Listen-on still rejects the whole plan. Distinguish KEEP from OFF, and compare repeated requests against effective state rather than slot number alone. Inactive resources need not start just to establish convergence.

Hold a result while admitting a newer command or changing Talk/MuteSync through another control. The old result must not start a mutation or restore stale capture intent. Interrupt after a committed occurrence too: retain its actual effects and report the unattempted remainder. Inject a post-commit activation failure and distinguish saved configuration from effective degradation; a later Status in that failed plan must remain unattempted. Recover with a fresh command and an ordinary phrase. Verify that ALL OFF and Captions OFF leave voice input available without a caption renderer. Literal ALL ON success additionally requires a working caption destination, not merely an accepted start.

For connected automated evidence, retain the default composed voice runtime and replace only named input/device/provider boundaries. A direct transcript callback skips recording and recognition. Match the same identity across the complete path and observe positive ordinary conversation delivery separately from command non-leakage. Compare equal short baseline/candidate idle windows and conversation inputs; record microphone opens, provider/model replacements and timing boundaries. An HTTP recognizer fixture establishes adapter handoff, not acoustic recognition or resident GPU reuse.

**SteamVR voice-input experiment (Windows):** Build the [standalone probe](../native/overlay/probes/passive_input/Cargo.toml) and rehearse the [Korean operator guide](../native/overlay/probes/passive_input/guided.ps1) before putting on the headset. Rehearsal does not sample VR input.

```powershell
$target = Join-Path $env:TEMP 'puripuly-passive-input-probe'
cargo build --locked --manifest-path native/overlay/probes/passive_input/Cargo.toml --target-dir $target
if (-not $?) { throw 'Input probe build failed.' }
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\native\overlay\probes\passive_input\guided.ps1 -Rehearse
```

For the live session, turn **Captions and Photo translation off** (or leave PuriPuly closed). Route normal Windows playback to the headset for the spoken instructions. On the operator's single start signal run the same PowerShell command **without `-Rehearse`**, once. Enter VRChat through SteamVR, close the dashboard, and release both left-hand buttons. The probe waits up to ten minutes for game focus, tracking and neutral input, then observes for up to four minutes. Follow the Korean instructions without returning to chat. This test narration is **not** a microphone Ready cue. Without headset playback, use the steps below; `-TextOnly` suppresses narration.

With the left controller just forward of the left ear, near but not touching the headset:

1. Hold Trigger, add Grip, release Trigger, then release Grip. Pause about a second at each state.
2. Tap both buttons together briefly, then release both. Count a brush when the same turn in the same uninterrupted session reports `Candidate → Cancelled(Brush) → Rearmed`, without `Admitted` or `Released`. Use the recognizer's clock tests for the 150 ms admission boundary. Controller polling cannot establish the exact physical press duration; do not repeat a qualifying hardware observation to obtain a sub-150 ms timestamp.
3. Hold both for a second, then lower the hand to the waist and return to the temple **without releasing**. Release both. Make a fresh normal hold and release at the temple. This distinguishes physical cancellation from a valid next turn.
4. At the waist, press both first. Bring the still-held chord to the temple, pause, then release. Moving into the zone must not activate it.
5. At the temple, hold both for at least seven seconds, then release fully. This checks the six-second hold limit.

After the spoken course, keep the dashboard closed. If time remains and a gesture was missed, the guide can prompt for it again in the same run. A fresh hold after cancellation may require repeating the cancellation first. Read the per-case results in the UTF-8 file printed as `guide_log`; completed cases survive interruptions, but an unfinished gesture is not a successful release. Record the controller profile, whether Captions/Photo stayed off, and whether VRChat also responded. These measurements exercise the **probe's** recognizer, not app capture, ASR, headset audio delivery or the product's idle cost. For button-only diagnosis, run `& (Join-Path $target 'debug/puripuly-passive-input-probe.exe') left 45`.

## Captions and output

Submit long known [manual text](cli.md#manual-text) through the changed output path and inspect wrapping, clipping and content at the intended destination. Send a correction or clear it when revision order matters. The same turn can succeed on the Dashboard and fail on the headset. A local [OSC](vrchat-osc.md) packet proves delivery order, not game display duration.

For startup or fallback, distinguish the notice, `overlay status` readiness and the first readable new caption; check that fallback preserves the saved target. For stale content, match the Python revision to the [native renderer](../native/overlay/README.md) submission and then observe the display. For History, revise a row while reading an older one and check both content and scroll position.

## Image translation

Offer a newly captured synthetic image, pull to authorize it, and follow that photo/attempt to the translated headset card. The [watcher](../src/puripuly_heart/core/photo/capture.py) establishes acquisition, the provider request establishes upload, and the headset establishes masking, placement and legibility. An offer alone must not cause upload. For renderer recovery, hold one request across replacement and count submissions for the same attempt.

When only pixels are in question, the [offline renderer](../native/overlay/README.md#offline-rendering) compares supplied images and blocks without a provider or headset. For a provider comparison, reuse the prepared image, language and instructions and inspect the composites, not just parsed boxes. Use a disposable stage when verifying bundled fonts or other installed resources.

## Chatbot

In the Agent tab, ask Puri for a concrete caption change. Compare the proposal with the request, approve it, inspect the terminal tool result and effective setting, then send text to the affected caption surface. Declining before approval is not cancelling after commit; a plausible reply establishes neither result. For support uploads, use a local receiver and disposable profile: distinguish consent, server acceptance and the visible receipt, and ensure receipt failure does not repeat an accepted upload.

The [chatbot benchmark](../benchmarks/chatbot/README.md) separates controlled wiring from live-model quality and calibration. For a service change, use [isolated Broker/Relay setup](../services/agent-relay/README.md#local-development) and match the installation's token exchange to its authenticated stream; health responses prove only reachability.

For provider comparisons, select the target models on the isolated Relay, not through the simulator's user/judge settings. Export trusted context in the measured provider mode; Muse runs also require `--source-revision <commit>`. Use an exclusive provider window: Muse campaigns run one dialogue at a time and wait one clean minute at batch start, pace Google before sending each message against rolling input usage, and pace every Muse continuation. First-presentation and dialogue times can include those waits; per-call times exclude them. Check the remaining shared free allowance once per batch. After a legitimate reset, resume only missing logical runs: for example, if repetition 1 is saved, add `--case recognition-capture-off --repetition 2 --repetition 3 --output resume-2-3.json` to the original `run` command, replacing its case selection and output. Keep both reports and journals; a partial batch cannot qualify the full catalog. Retain failed calls and conflicting model or charge receipts. `decision-replay --help` compares the same captured inputs through the production Relay without rerunning Google.

For fallback checks, use ordinary chain mode (`AGENT_DECISION_MODE=chain`, `AGENT_MUSE_MODE=qualified`) and inject provider failures rather than consuming real allowances. Distinguish provider cooldowns and account limits from Puri's installation and turn limits. Follow the same turn through a tool continuation and a partial-stream interruption: verify that its selected route persists, admission settles once, and a completed action is not repeated. Repeat the exhausted-primary case with `AGENT_MUSE_MODE=disabled` to verify that the fallback stops while the primary remains usable when eligible. Benchmark-only modes do not establish ordinary fallback behavior. Check direct-provider data terms separately from gateway privacy controls before using real conversation data.

For installation-proof changes, compare fresh, already-bound and never-bound profiles against the [cutover policy](https://github.com/kapitalismho/PuriPuly-heart/blob/817040b5db430fb048cd15e8e7a58782b1203236/audits/issue-567/migration.md). After interrupted rotation and restart, verify identity, entitlements and credential continuity with a fresh new-key proof, not an existing bearer. Old-key proofs must remain rejected after commit; an old-key-only rollback is not recovery.

### Relay deployment

For the [Relay workflow](../.github/workflows/deploy-agent-relay.yml), migration 0009 is a maintenance cutover. Serialize Worker and D1 changes, including dashboard changes. First stop chat on the **serving** canonical Worker (`AGENT_SERVICE_ENABLED=false` at 100% traffic), keep the candidate stopped, and allow at least six minutes for admissions to drain. Before applying migrations the workflow checks the serving version, its D1 binding and the absence of live chat leases. An Actions variable alone is not a stop. Databases older than migration 0004 need a separately reviewed earlier migration path first.

Late requests may fail closed during maintenance. If the code deployment fails after migration, leave chat stopped and roll forward with reviewed route-compatible code; do not roll back to the old Worker or restore its model. Verify the stopped deployment before a separate, authorized enablement. Enabled chat requires the OpenAI, direct Gemini Decision and OpenRouter secret bindings; their presence and a rejection smoke do not establish provider access or data terms.

Canonical configuration selects the ordinary decision chain and the adopted Muse fallback while keeping chat admission stopped by default. The production Actions variable `AGENT_MUSE_MODE` may be `disabled` or `qualified`; unset or empty uses the checked-in mode. For a persistent fallback rollback, select `disabled` and perform a separately authorized, guarded code-only deployment. Confirm that eligible Terra requests still work and exhausted Terra requests stop without Muse; no schema rollback is needed. A dashboard-only mode change is overwritten by the next canonical deployment. Production preparation rejects benchmark-only modes, and the canonical decision mode stays `chain`.

## Build and packaging checks

A source checkout can find a DLL, font, model or prompt that an installed app cannot. Use a disposable stage and trace loaded resources to that copy via the [runtime layout](../src/puripuly_heart/runtime_layout.py) and [release evidence checks](../tests/release_evidence/). For a GUI renderer claim, capture the GUI child's stderr, identify its loaded library and observe that same process. For interrupted model downloads or repair, restart on the same disposable state and verify readiness only after integrity validation; preserve live workers and unrelated files.

For network claims, use the packaged app's ordinary CA/proxy path and identify its loaded TLS backend. Observe the negotiated key-exchange group on that connection; a cipher name or crypto wheel version is not evidence of it. An edge response may describe the proxy-to-server leg rather than the app socket; the [bounded Broker TLS probe](https://github.com/kapitalismho/PuriPuly-heart/issues/567#issuecomment-7405864865) describes attribution and privacy limits.

The [Native Release workflow](../.github/workflows/release-native.yml) builds the verified tag and stages a draft; [publication](../.github/CONTRIBUTING.md#releases) is separate. Source execution does not qualify a signed installation.

## Compose, maintain, report

Compose areas only where the change crosses them: a missing speech caption needs one phrase followed to its destination; wrapping can start with manual text; a Puri-driven caption change needs the committed tool effect before its visible result.

Report what ran, what was observed and the next unobserved boundary. Separate a product failure from unavailable hardware, credentials or tooling; do not turn a missing observation into a pass.

Keep this a map, not a regression diary. Update it when reusable entrypoints, prerequisites or evidence boundaries change. Keep issue-specific values, model/version matrices, reproduction steps and measurements with their owning issue, tests or specialist guide. Restoring documented behavior does not need another example; merge a new general lesson into the existing guidance rather than appending its incident.
