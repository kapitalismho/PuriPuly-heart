# Product-area verification

Choose the shortest path through the running app that reaches the changed behavior. For caption wrapping, start with [manual text](cli.md#manual-text). For missing speech captions, follow **one utterance** from capture to the display. Passing checks on unrelated inputs cannot establish that connection.

## Shared entrypoints and evidence

Match the loaded build and [CLI host](cli.md#entry-point-and-host-lifecycle) to the intended instance. Use the same `--config` for host and clients. A separate file alone does not isolate [runtime data](../src/puripuly_heart/runtime_layout.py), credentials, discovery, providers, telemetry, clipboard or output. Use synthetic inputs, disposable state and only authorized services and devices. On Windows, route Self OSC to an owned loopback sink even with OSC saved Off.

**Interruption and recovery:** Interrupt work while it is still pending, then send a distinct input. Silence alone cannot distinguish suppression of stale output from a broken restart. [Retained diagnostics](cli.md#retained-diagnostics-and-delivery-health) can help locate the last successful handoff.

**Comparisons:** Keep inputs and environment fixed, name the start and end of the measured interval, and retain failed runs. Screenshots and GPU readbacks can change the timing you are measuring.

**Windows source GUI:** Install the Flutter version pinned in [upstream-inputs.json](../native/windows_host/upstream-inputs.json) and run `uv sync --locked --extra dev --extra build`. Then run `flutter run -d windows` in [src/puripuly_heart/client](../src/puripuly_heart/client/). The app starts the core from the checkout's `.venv`. Restart it after Python changes. Release builds do not look for the checkout; use a debug or profile build from source.

**Rust core:** Build it with `cargo build --locked --manifest-path native/core/Cargo.toml -p puripuly-heart-core`. The window starts the command in `PURIPULY_HEART_CORE`, a JSON list, instead of the Python core:

```powershell
$env:PURIPULY_HEART_CORE = ConvertTo-Json -Compress @("$PWD\native\core\target\debug\PuriPulyHeartCore.exe")
```

Give it a copy of the settings, never the file a Python core is using. It finds the native speech library in the checkout's `.venv`.

### Isolated Windows GUI from an agent

Build the window once with `flutter build windows --debug` in `src/puripuly_heart/client`, using your normal environment. Then use a persistent Python cell. In a **copy** of the environment, point `USERPROFILE` at a temporary `profile`, and `APPDATA` and `LOCALAPPDATA` at its `AppData\Roaming` and `AppData\Local`. Create the directories. `config` is the path of a disposable settings file there; without the file, the app opens its first-run questions.

```python
window = Path("src/puripuly_heart/client/build/windows/x64/runner/Debug/PuriPulyHeart.exe").resolve()
with (profile / "gui.log").open("wb") as log:
    gui = subprocess.Popen([str(window), "--config", str(config)], env=env,
                           stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
client = [str(Path(".venv/Scripts/python.exe").resolve()), "-m", "puripuly_heart.main",
          "cli", "--config", str(config)]
```

Within a startup deadline, check `gui.poll()` for early exit and run `[*client, "app", "status"]` with `env=env` and a timeout. On failure read `gui.log` for the window and `puripuly_heart.log` beside the settings file for the core. For visual checks, observe the window itself. If the display is off, ask the owner to wake it. Stop with `[*client, "app", "stop"]` in the same environment with a timeout; the window closes with its core. Then use `gui.wait(timeout=15)` before cleanup.

### Clients

[client.py](../scripts/protocol/client.py) knows only the protocol. Use it to see exactly what a client receives, without a window. In an isolated environment, start a core, print its complete state and send one JSON command per line:

```powershell
uv run --locked python scripts/protocol/client.py launch -- python -m puripuly_heart.main run-headless --config $config --attended
{"name": "text.submit", "arguments": {"text": "hello"}}
```

For the [Rust core](architecture.md#rust-core), put the path of `PuriPulyHeartCore.exe` in place of `python -m puripuly_heart.main`.

`settings.apply` also needs the `revision` shown in the `settings` section. For scripts, import `CoreClient` and `LaunchedCore` from the same file.

[replay.py](../scripts/protocol/replay.py) plays the [reference recordings](../protocol/recordings/) against a core and compares command results, translation requests, conversation, OSC messages, caption scenes, dashboard switches and which sentences reached recognition. It does not compare timing, interim text or logs. A recording that needs a missing speech model is skipped. `--core "<command>"` tests another core, `--jobs 4` runs four recordings at once, and `--record` replaces the reference, so use it only when the new behavior is intended. Its [stand-in core](../scripts/protocol/stand_in_core.py) replaces the microphone, loopback and caption window, and recognition and translation answer with the recorded text. The stand-in devices can also refuse to open, stay silent, disappear and return. A match does not establish real devices, providers or anything drawn on screen.

To check recovery, drop the connection without `bye`, reconnect and compare the state with a client that stayed. A recording can also kill the speech worker, the core or the window. To check two clients, let both change the same thing and one leave midway.

## Settings and application management

Change a preference in Settings or via [CLI](cli.md#settings-and-runtime-state). An accepted request may still be pending. Compare the [terminal result](cli.md#operation-results-and-retries), saved preference and [active resource](architecture.md). Restart on the same state to check persistence. A saved provider need not be connected.

For an incoming [OSC setting](vrchat-osc.md), use owned loopback ports and echo the advertised initial value before editing. Startup synchronization can otherwise ignore the change.

**Presets:** Compare `presets inspect` (`active_slot`, each slot's `state`) with the dashboard deck and Settings > Presets after each save, apply or settings change. Seeding happens only when every slot is empty, so test it on a fresh settings file and restart once to see that it does not repeat. An apply that the deck shows but `presets inspect` does not, or the reverse, is a presentation fault. `PuriPuly_Preset` publishes the active slot only while settings still match it; send `1`–`3` over loopback and match the echo to `presets inspect`.

**Voice Control preferences:** Change them in Settings > Voice Control or with `voice-input set`, then restart on the same state and compare `voice-input status` and the saved `intent.voice_input`. Without SteamVR, enabling reports a failed session but keeps the saved choice.

## Speech recognition and translation

Feed a known phrase through Self or, with consent, Peer. Match the channel and turn in [events](cli.md#events-and-privacy) from final transcript to translation. A [prepared recording](../benchmarks/asr/README.md#prepared-application-input) supplied at the capture source exercises voice detection, recognition and publication without a physical microphone.

[Recognizing a WAV file](cli.md#recognizing-wav-files) runs cutting and recognition alone. [Audio tests](cli.md#peer-capture-and-audio-tests) stop before recognition. [Backend probes](cli.md#independent-component-checks) bypass capture and publication. [Voice command interpretation](cli.md#voice-input) starts with a transcript and returns a plan without executing it.

For local CPU ASR changes, run the [Japanese benchmark](../benchmarks/asr/README.md) on frozen inputs and compare candidates serially on the same machine. Keep hint modes and the term suite separate from the no-hint primary cells, freeze protocol files before inference, and record runtime evidence and judge spend. Benchmark output does not establish application capture, caption publication or translation behavior; observe those through the running app.

## Captions and output

Submit known text and inspect wrapping, clipping and order on the target surface. For a stale VR caption, match the [scene revision](architecture.md#output-and-context) to the [native submission](../native/overlay/README.md), then observe the display. An [OSC packet](vrchat-osc.md) establishes what was sent, not what VRChat displayed.

For desktop caption motion, record the caption window. The [VR probe](../scripts/measure_vr_caption_motion.py) measures application submissions, not when a frame reached the headset.

### SteamVR without a physical headset

SteamVR's Null Driver runs the real compositor without simulating streaming or headset optics. On Windows with [native build tools](../native/overlay/README.md#build-and-verification) and SteamVR installed:

```powershell
cargo build --locked --release --manifest-path native/overlay/Cargo.toml --example null_mirror --target-dir "$env:TEMP\ovt"
$probe = "$env:TEMP\ovt\release\examples\null_mirror.exe"
uv run --locked --extra dev --extra build python -m scripts.steamvr_null $probe
```

This checks isolation and readback without starting SteamVR. Reserve an idle session before live use. Add `--live` for calibration alone. If markers don't appear, change and disappear in both eyes under `build/steamvr-null/<run>`, the result is inconclusive.

To observe the app, import `null_headset` from [scripts.steamvr_null](../scripts/steamvr_null.py) and pass the probe executable as a `Path`. Inside `with null_headset(probe) as vr:`, launch the app with `env={**app_env, **vr.env}`, sample both eyes with `vr.capture()` before and after input, then stop the app.

The private voice notice line is drawn on the caption texture, so the same capture shows it below the captions while SteamVR captions are ready. The Null Driver has no controllers: it cannot start a gesture or show haptics, so those need a headset.

## Image translation

Offer a synthetic image. The offer alone must not upload it. Pull to authorize upload, then match the provider request and headset card to the same photo attempt. For a custom server, verify that `photo.test_coordinates` or the first automatic-coordinate photo sends a synthetic calibration image and that `photo.status` reports the saved coordinates.

[Offline rendering](../native/overlay/README.md#offline-rendering) isolates masking and typesetting. Compare the original with `erased.png` for leftover source text, then `erased.png` with `composite.png` for translation placement. Check legibility in the headset.

The [photo benchmark](../benchmarks/photo/README.md) uses the frozen v1 manifest at `%USERPROFILE%\Documents\dev\benchmark-data\puripuly-photo\v1\manifest.json` on the benchmark workstation, outside the checkout. Keep photos, responses and rounds private. Use only owner-approved paid keys for live comparisons.

For [photo fonts](../native/overlay/README.md#offline-rendering), switch the source language with the network blocked or a font file corrupted. Photos still render with the bundled face; after recovery, the next photo uses the downloaded one without a restart.

## Chatbot

Ask Puri to change a caption setting. Compare the proposal with the request. After approval, check the tool result and effective setting, then send text to the affected surface. Declining a proposal is different from cancelling after the change took effect.

The [chatbot benchmark](../benchmarks/chatbot/README.md) separates simulated tool use from live model quality. Neither establishes an app effect. For [isolated services](../services/agent-relay/README.md#local-development), verify [key cutover](https://github.com/kapitalismho/PuriPuly-heart/blob/817040b5db430fb048cd15e8e7a58782b1203236/audits/issue-567/migration.md) with a fresh proof after restart, not a cached token.

## Build and packaging checks

A source run can find fonts, models or DLLs missing from Setup. Trace the files loaded by the running app to the staged copy, not the checkout. The [Native Release workflow](../.github/workflows/release-native.yml) runs manually on `dev` for a verified tag and produces a draft, not a published or signed installation.
