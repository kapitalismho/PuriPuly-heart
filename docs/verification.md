# Verification

Start with the result at risk. A saved caption preference, a scene sent to a renderer and words visible in a headset are three different claims.

## Four layers of evidence

| Layer | What it can establish |
| --- | --- |
| Compiler | Rust types and Dart analysis rule out invalid uses before the app runs. Check generated protocol types against the [message definitions](architecture.md#from-a-decision-to-the-screen). |
| Quint | Explore event orders that matter: cancellation, late answers, retries and competing work. Replay model steps against the implementation and compare observable effects. Sampled runs are not exhaustive proofs. |
| Code tests | Protect repeatable failures in real implementations, such as parsing, migration, data loss or incorrect calculations. A second check is useful when it catches a different error. |
| Agent operating the app | Drive the running product and observe the changed result where it matters. Only this layer establishes a product behavior change. Missing access leaves that claim open. |

These layers answer different questions, not a fixed sequence. For an ordering fault, compare the model with observable Rust effects, as in [chatbox cancellation](../src/puripuly_heart/core/crates/vrchat/spec/chatbox.qnt) and [what Rust sent](../src/puripuly_heart/core/crates/vrchat/tests/spec_replay.rs).

## Choosing checks

Run `python -m scripts.ci.verify --base origin/dev --list` from the repository root to preview the affected checks. Omit `--list` to run them, or use `--full` instead of `--base origin/dev` for all areas. The [shared runner](../scripts/ci/verify.py) requires `quint` on `PATH` to replay the core, Broker and Relay models; plain Cargo and Vitest runs can skip it. [Model checks](../scripts/ci/check-models.py) test invariants independently of replay.

[PR CI](../.github/workflows/pr-ci.yml) selects affected components and Rust consumers, including the [Windows client](../.github/workflows/flutter-client.yml) when needed. Unknown inputs trigger all checks. Merge Gate requires every selected check to pass. [Scheduled CI](../.github/workflows/scheduled-ci.yml) checks `dev` at 18:00 KST on Mondays, Wednesdays and Fridays and avoids repeating a full run on the same commit. Use **PR CI → Run workflow** to run all checks again.

## Running from source

On Windows x64 use Visual Studio's desktop C++ tools, the Windows SDK, [pinned Rust](../rust-toolchain.toml) and [Flutter](../src/puripuly_heart/client/.fvmrc). From the repository root:

```powershell
cargo build --locked --manifest-path src/puripuly_heart/core/Cargo.toml -p puripuly-heart-core
pwsh -File scripts/ci/stage-onnxruntime.ps1
```

This builds the core and [CLI](cli.md) in `src/puripuly_heart/core/target/debug` and stages the speech library. Add `--release` to Cargo for the release profile. In `src/puripuly_heart/client`, `flutter build windows --debug` builds the window. `flutter run -d windows` uses the normal user profile unless isolated.

The [window](../src/puripuly_heart/client/lib/core/paths.dart) prefers a core beside the executable. Only non-release windows also search the checkout, choosing the newer debug or release binary. Rebuild changed code, restart and check the loaded paths. Local recognition may also need the [ASR](../scripts/ci/build-asr-worker-release.ps1) or [Kanaria and TinyASR](../scripts/ci/build-transducer-asr-worker-release.ps1) worker and its model. Python is for tools, not app startup; `uv sync --locked` prepares the tools.

## Isolated runs

Use synthetic inputs and a disposable profile. In a **child environment** point `USERPROFILE`, `APPDATA` and `LOCALAPPDATA` at fresh directories. Give the window and CLI the same environment and absolute `--config` path. Changing that path alone does not isolate Windows credentials, clipboard, devices or network traffic.

A copy of the [recording profile](../protocol/recordings/profile/settings.json) uses encrypted-file secrets; set a temporary `PURIPULY_HEART_SECRETS_PASSPHRASE` in the child environment. Disable unrelated activity, including photo capture and telemetry. Route Self chatbox output to an owned loopback sink even with OSC controls off. Use only authorized services and devices.

For GUI checks, launch `build/windows/x64/runner/Debug/PuriPulyHeart.exe --config <path>` from the client directory as a child process with redirected logs. A service waiting for readiness can hang. Bound the wait for `app status`, watch for early exit, then use `app stop` on that instance and wait for the child to exit before cleanup.

## Choosing an observation

| Question | Evidence and limits |
| --- | --- |
| Did a setting take effect? | Compare the terminal operation, saved value and active resource. Restart on the same profile for persistence. Exercise the control itself for a UI claim. |
| Where did speech disappear? | Follow one known utterance through capture, transcript, translation and destination. [Prepared audio](../benchmarks/asr/README.md) can replace a microphone. WAV recognition alone bypasses capture and publication. |
| Are captions correct? | `text submit --stdin` bypasses recognition. Observe wrapping, motion and expiry in the target window or compositor. A local [OSC packet](vrchat-osc.md) is not evidence of display in VRChat. |
| Was a photo sent and shown? | Distinguish offer, authorized upload and visible result for the same synthetic image. [Offline rendering](../src/puripuly_heart/overlay/README.md#offline-rendering) isolates pixels, not consent. |
| Did Puri change the app? | Compare proposal, approval, operation result and actual effect. [Simulated conversations](../benchmarks/chatbot/README.md) cannot establish the last one. |

For interruption, stop pending work and send a distinct next input. Silence alone cannot distinguish suppression of stale output from a broken restart.

### Clients and recordings

[Protocol client](../scripts/protocol/client.py) shows what a window could receive. [Replay](../scripts/protocol/replay.py) runs the real core with substitute devices, services or renderers. A match covers the recorded outputs, not real hardware, timing or screen appearance. Report skipped inputs separately. Replace a reference only for an intentional change.

### SteamVR without a physical headset

[SteamVR Null Driver tooling](../scripts/steamvr_null.py) captures both eyes of the real compositor. Build the [overlay](../src/puripuly_heart/overlay/README.md#build-and-verification) example `null_mirror` and optionally `null_controllers` alongside it. Reserve an idle SteamVR session. `--live` checks calibration; for app evidence, launch the app with `null_headset`'s environment and capture before and after the input.

Virtual controllers can drive gestures and record haptic requests. They cannot establish perceived vibration, headset optics or streaming quality. A failed calibration is inconclusive.

## Build and packaging checks

A source run can use files missing from Setup. Check the installed build and the assets it actually loads. [Native Release](../.github/workflows/release-native.yml) runs all checks on the [verified tag](../scripts/ci/read-project-version.py) commit before packaging. It checks installation, repair and removal before staging a draft. Dispatch it manually from `dev`; it does not publish or sign the release.

For comparisons, hold input and environment constant, name both ends of the measured interval and retain failures. A capture can change the timing it measures. Keep run-specific evidence on the issue or PR.
