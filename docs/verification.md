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

For [local models](cli.md#local-speech-recognition), distinguish installed assets, saved selection, the resident worker and the next actual utterance. A rejected switch must preserve the working channel, including a Peer sharing the GPU. A new final on the old model and a successful supported switch test different outcomes. Live hint edits take effect on the next eligible Self utterance, not by merely saving the hint list.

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

**Packaged P2P transport check ([#498](https://github.com/kapitalismho/PuriPuly-heart/issues/498), milestone 1):** Start two copies of `PuriPulyHeart.exe --headless p2p-transport-check` with separate isolated profiles and redirected stdin/stdout. Use only the owner's machines: this connects to the public HyperDHT, and a connected peer learns the client's IP. The check sends synthetic heartbeats, not speech. Normal startup must not start the helper or announce a topic.

1. Keep stdin open. On each client record `helper_started`, `bootstrapped`, and `listening` separately. If Windows asks about firewall access, only the owner chooses whether to allow it; do not add a rule for the test.
2. To simulate a roster change without reading VRChat logs, begin on different random topics. Then write and flush the same JSON line to both processes: `{"op":"topic","topic":"<fresh 32 random bytes as 64 lowercase hex digits>","generation":2}`. Use generation `1` for the initial topics. Do not save or publish the topics. Time the change to the first lookup result (`discovered`), open stream (`connected`), and matching `heartbeat` at **both** clients. An inbound connection need not produce a local lookup result. Rotate again: a heartbeat from the new generation can arrive over the existing connection without rediscovery.
3. Terminate only one check's helper, not the app. Verify its replacement rejoins and both clients receive fresh heartbeats. Where the owner can suspend/resume or change networks, record the last heartbeat before the interruption and the first current heartbeat after recovery. Label a paused process, a real system sleep, a reconnect to the same network, and a switch to a different network separately.
4. Send `{"op":"stop"}` or close stdin. Confirm both app and helper processes exit. Keep timeouts and failures in the trial count. A same-PC connection through a public lookup does not test traversal between home networks. Do not infer VRChat eligibility, transcript delivery, or a change to Peer routing from this check.

**Small-group originals ([#498](https://github.com/kapitalismho/PuriPuly-heart/issues/498), milestone 2):** Use `PYTHONPATH=src python -m pytest -s tests/integration/test_p2p_runtime.py` with the locked project Python. Stage the pinned helper under `build/p2p` or set `PURI_TEST_P2P_STAGE` to the matching stage. Use synthetic room logs, recorded or synthesized speech, a private test DHT, and owned translation and OSC endpoints. Never use a real room, a public topic or a provider key for the offline test. For desktop presentation, supply a matching development client (`FLET_VIEW_PATH`) and a new `PURI_TEST_P2P_DESKTOP` evidence directory.

Follow one native Self final through the receiver's translation request, caption and new context. Compare a retransmitted ID with two different IDs carrying identical text. Interrupt a connection: check that new input comes from game audio, not both routes. Move rooms with a Gemini result pending. Speak again after the crossing utterance ends, without waiting for idle timeout or closing the old connection in the fixture. Check that the old result reaches local Self only and the next room receives the fresh original. Record the previous utterance end, fresh sender readiness, receiver switch and first fresh caption separately: connecting is not the same as displaying a subtitle. An OSC receipt proves delivery to the sink, not display in VRChat; scripted events do not establish real Gemini fragment frequency or recovery time.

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

## Image translation

Offer a fresh synthetic image. The [watcher](../src/puripuly_heart/core/photo/capture.py) establishes acquisition; an offer alone must not upload it. Pull to authorize, match the provider request to the same photo attempt, and observe the headset card for masking, placement and legibility. A recovered renderer can redisplay the attempt without repeating the upload.

[Offline rendering](../native/overlay/README.md#offline-rendering) isolates pixels with supplied images and blocks. It does not exercise authorization, a provider or the headset. For installed fonts or resources, use a disposable stage.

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
