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

For a GUI capture, confirm the display is on: display-off captures can contain only window chrome or transparent pixels. Ask the owner to wake it rather than sending input or changing power settings.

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

For **Gemini 4 Live Translate** (Settings → API), make the text provider unavailable and replay a short phrase and one that continues after a pause, releasing PTT or mute on the last word. The last translated words should arrive; no captured audio should follow mute. With two Self targets, hold or fail one session: the other language should still reach the chatbox. Keyboard text should go only to the selected text provider. See [#571](https://github.com/kapitalismho/PuriPuly-heart/issues/571) for observed timings.

For [local models](cli.md#local-speech-recognition), distinguish installed assets, saved selection, the resident worker and the next actual utterance. A rejected switch must preserve the working channel, including a Peer sharing the GPU. Compare the switch receipt and `gpu status` before and after: rejecting a missing target stays `degraded` and names that model as a cause, while the runtime keeps reporting the resident model as ready. A new final on the old model and a successful supported switch test different outcomes. Live hint edits take effect on the next eligible Self utterance, not by merely saving the hint list.

Observe pending installs through completion or cancellation, including whether cancelled capture stays off. Check the batch receipt as well as individual assets. Verified bytes supplied at the transfer boundary exercise staging and integrity, not CDN access. For model comparisons see the [ASR benchmark](../benchmarks/asr/README.md) and [prepared application inputs](../benchmarks/asr/README.md#prepared-application-input). Frozen replay is not live two-party capture, meaning equivalence or game responsiveness.

### Local GPU selection

Use an isolated Windows profile and the bundled CPU/Vulkan runtimes. From source, prepare Gemma with `uv run --locked python -m puripuly_heart.release_evidence.managed_gemma_distribution prepare`. Inspect `settings choices` → `stt.gpu_device_id` and `translation.gpu_device_id` or the ASR and LLM GPU cards. Each lists physical adapters, not separate CUDA entries. Auto prefers an [eligible GeForce](../src/puripuly_heart/core/gpu_devices.py); picking an adapter limits acceleration and Vulkan recovery to that card. Do not equate backend ordinals. To force Vulkan for diagnosis, prefix a discovered ID with `vulkan:` in CLI settings (for example `vulkan:Vulkan0` for Gemma). Select the plain ID to restore automatic backend choice.

Check discovery, CPU, cloud and AMD without downloading a CUDA package. On Windows GeForce without a toolkit, enable each local GPU engine independently. Inspect the worker and server DLLs and child PATH: [ASR CUDA 12.9](../src/puripuly_heart/core/local_asr/cuda_package.py) and [Gemma CUDA 13.5](../src/puripuly_heart/core/local_translation/cuda_package.py) must load from separate private directories. Check a real utterance, manual translation and both together. Reopen the same state offline to check reuse. A device list alone does not exercise BLAS kernels.

### Managed Gemma GPU translation

With the GGUF installed, enable local GPU translation. Interrupt preparation with `gemma cancel`, wait for settlement, then retry. Compare Dashboard progress with `models status` → `gemma` (`backend` is intent; `effective_backend`, `device_id`, `device_name` and `backend_reason` describe the result). Check translation through Vulkan after a failed CUDA download; restart to retry CUDA. Check the staged tree with `managed_gemma_distribution verify-package <stage> --launch` and `verify-installer installer.iss` using the same module invocation.

For a matched comparison, use the two server paths and [pinned weights](../src/puripuly_heart/core/local_translation/assets.py) on **one host**. On Windows:

```powershell
uv run --locked python scripts/compare_gemma.py --vulkan $vk --cuda $cuda --gpu 'RTX 4090' --e4b $e4b --26b $large --output geforce.json
```

For Windows Vulkan-only regression checks omit `--cuda`. Compare each release with its own pinned server and the same inputs and profile.

For a Linux GeForce Pod, obtain a live quote and spending authorization first. Use Ubuntu 24.04 x64 with `NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics`, the NVIDIA Vulkan ICD and Vulkan loader. Prefer a full CUDA 13.5 driver. On RTX 4090 the comparison also accepts R595+ with driver API ≥13.2 under [CUDA minor-version compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html): require native SM89, disable PTX JIT and check a CUDA 13.5 cuBLAS computation before loading weights. Report this separately from full-driver results. Verify the [b12774 release digests](https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/b12774) for the Ubuntu x64 Vulkan, CUDA 13.5 and companion cudart archives. Extract Vulkan separately and both CUDA archives together, stripping their top-level directories. Run **inside the Pod** before downloading weights:

```sh
uv run --locked --with psutil --with nvidia-ml-py==13.620.70 python scripts/compare_gemma.py \
  --vulkan "$vk" --cuda "$cuda" --gpu 'RTX 4090' --preflight --output preflight.json
```

Only after both probes identify the same GeForce, replace `--preflight --output preflight.json` with `--e4b "$e4b" --26b "$large" --output geforce.json`. Inspect server GPU and offload evidence, outputs, errors, memory sampling and NVML PID attribution (container IDs may differ). Export both reports before terminating the Pod and removing its experiment storage. This measures resident translations after prefix preparation, not Windows DLL deployment, VRChat or frame times. For split-runtime comparisons, keep the LLM build fixed, vary only the ASR toolkit in matched builds and distinguish those results from prebuilt packages. Check loaded libraries in both processes and use proportional set size rather than adding resident memory twice for shared pages.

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

When a multi-page Self chatbox translation is revised, only changed pages should be resent.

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

### Caption motion and reading aids

**VR caption motion (Windows):** Expect smooth motion with Wide Max output (3072 pixels across, corrected texel aspect). If SteamVR cannot apply the correction, expect H2 (1536 pixels, square texels) at the same physical size; set `$env:PURIPULY_CAPTION_MOTION = 'h2'` before launch to force it. Compare a lone Self caption, a second speaker joining, replacement of both turns, an interruption mid-move, a translation revision, expiry and clear. Survivors move continuously, entrances fade in, a known expiry fades, a clear removes immediately and nothing draws after settling.

**Placement:** On an empty panel the first caption takes the upper slot; a second fills the lower slot without moving it. A survivor keeps its slot across expiry, revisions, late readings and renderer restarts. Only a newer turn pushes a lone lower turn up, and removing that turn mid-push must not reverse the survivor. After clear or full expiry, the next caption starts at the top.

**VR (Compatibility Mode):** Compare on and off. An update followed by silence gets one extra submission of the settled image after about 100 ms, not periodic repeats. A clear before the retry must not bring back a stale image.

**Desktop caption motion:** Use the matching rebuilt Flet client and the same cases. Dragging or resizing in edit mode must not move the background with the cards or replay an entrance. The settings preview is not an animation test.

- **Desktop:** `uv run --locked --with pillow --with windows-capture==2.0.1 python scripts/measure_desktop_caption_motion.py visual <fresh-dir>` captures the owned window. The [desktop probe](../scripts/measure_desktop_caption_motion.py) also has `timing` for the Flet client and `stages` for Python work; run them separately. A Python page update is not a displayed frame.
- **VR:** Stage the [native renderer](../native/overlay/README.md#build-and-verification), then run the [VR probe](../scripts/measure_vr_caption_motion.py) with `--preflight` and `--exe <staged-exe>` using both `--order wide-h2` and `--order h2-wide`. An `effective_output` that differs from `requested_output` invalidates width comparisons. Probe intervals are application submissions, not headset display timing.

The [`caption_motion_trial`](../native/overlay/examples/caption_motion_trial/main.rs) example compares the smooth variants with Basic scroll and stationary controls offline (`--case compare`, `daily`, `stress`) and checks submitted pixels against an independent composition. It exercises drawing and motion, not application startup or retry policy. For a worn-headset session, run the VR probe's `--rehearsal` first; `--session` replays only that rehearsed stage. Native success does not establish headset readability. Large custom calibrations can exceed texture limits and fail explicitly; that is not a visibility result.

**Reading aids:** Enable a reading aid in Settings → Overlay and submit known text with each translation target. Observe History and the overlay separately; a reading on one target does not establish another. The Dashboard shows no readings. Include text without detected-language metadata, mixed punctuation, Latin and emoji, and Han-only text, which should stay unannotated without evidence. For the Japanese dictionary, cancel a download, retry, then restart on the same disposable state to confirm reuse. With readings on, the overlay window must not grow; when guides cannot fit, base text remains and readings are omitted.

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
