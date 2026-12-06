# Product-area verification

Choose the observation that distinguishes the suspected failure from the next plausible one. An accepted command, a saved preference, a completed translation, and visible text are different results. Start at the first affected boundary and follow the same input far enough to support the intended claim.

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

For a Windows Dashboard GPU-memory comparison, launch the same verified **development client** in fresh processes: leave `FLET_NO_IMPELLER` unset for the default renderer and set it to `1` only in the comparison child's environment. This is not a setting for the packaged app. Keep the window, DPI, content and adapter the same; confirm hardware 3D work on that adapter for both clients. Sample dedicated and shared GPU memory for the client PID and the matching adapter before taking screenshots, then check the adapter again after the client exits. Compare repeated native Flutter readbacks within each renderer before comparing between them. A readback can show a text or color difference, but does not measure when the monitor displayed it.

For a same-renderer comparison, use one fresh client for GPU counters and another for screenshots. Leave screenshots disabled throughout the counter run: taking a screenshot can itself raise the client's GPU memory. Sample the same PID before opening a tab or dialog, after closing it, and after the next ordinary Dashboard update. Repeat the cycle to distinguish retained memory after a quiet close from growth on every visit. Replay the actions in the screenshot client to check the rendered content; do not add redraws to the counter run to force memory down.

## Settings and application management

To distinguish a failed save from a failed activation, apply a harmless change in an isolated instance using Settings or [`settings apply`](cli.md#settings-and-runtime-state). Read the terminal result, saved value and effective state. Stop that instance, start a different process on the same state and compare. A preference that survives restart may still point to a provider that could not start. [Account controls](cli.md#credentials-authorization-and-consent) let you inspect sign-in separately from provider readiness.

To check an incoming [OSC setting](vrchat-osc.md), configure Manual mode with two owned loopback ports. Listen on the app’s send port before startup. Echo the parameter’s initial value to the app’s receive port, then send the edit: a different value received during startup synchronization can be ignored. For example, with Korean as the primary language and Local CPU Auto selected, echo `PuriPuly_SelfSrcLang2=255`, then send `7` (English). Check `settings current` for the saved `en` and the UDP reply for `255` (inactive). This checks the app and wire, not a VRChat menu.

For changes to a control itself, exercise it in the assembled client. For example, follow a distinctive Settings card through scrolling, a reversal and a tab switch. A restored visible anchor answers the navigation question; callback counts and frame timings explain cost, not what was visible. The [wheel investigation](https://github.com/kapitalismho/PuriPuly-heart/issues/563) has the matched-input measurement method.

## Speech recognition and translation

Feed a known phrase through an owned source on the intended Self or Peer channel. Match its audio, final transcript, provider request and translation using [status and events](cli.md#events-and-privacy). When changing recovery, interrupt that stage and send a distinct fresh phrase: this separates a lost new result from a late old one. On Windows route Self OSC to an owned loopback sink even with saved OSC Off; [Peer capture](cli.md#peer-capture-and-audio-tests) requires consent.

Choose the entrypoint by the suspected loss. [Audio tests](cli.md#peer-capture-and-audio-tests) reach input/VAD; a generated tone from a selected Windows process exercises actual acquisition. [Component probes](cli.md#independent-component-checks) isolate a backend. [Manual text](cli.md#manual-text) starts after recognition, which makes it useful for an output bug but not a microphone bug.

For a recognition comparison, replay the same recording at the same pace and compare ordered words and first usable text, not just the number of final events. The [ASR benchmark](../benchmarks/asr/README.md) defines what its decode and replay timings include.

If a registered or explicit GGUF produces no benchmark result, check `initialization_error` in `*-meta.json`. When activation and cleanup both fail, this field records the activation error; no decode was timed. Final shutdown retries the worker close. If it still fails, the command reports the close error and the metadata has no successful cleanup record.

**GigaAM v4 on Windows CPU:** Try a fresh profile and one with `local_gigaam` saved and only v3 installed. Neither should show v4 as ready. Install v4, restart on the same settings, and inspect the selected model in the picker. With the matching staged worker, follow known Russian and English utterances through Self and Peer to a formatted final, translation and output. CPU Auto should use GigaAM for Russian and Granite for English. The configured source language is not a detected-language result.

**Packaged P2P transport check ([#498](https://github.com/kapitalismho/PuriPuly-heart/issues/498), milestone 1):** Start two copies of `PuriPulyHeart.exe --headless p2p-transport-check` with separate isolated profiles and redirected stdin/stdout. Use only the owner's machines: this connects to the public HyperDHT, and a connected peer learns the client's IP. The check sends synthetic heartbeats, not speech. Normal startup must not start the helper or announce a topic.

1. Keep stdin open. On each client record `helper_started`, `bootstrapped`, and `listening` separately. If Windows asks about firewall access, only the owner chooses whether to allow it; do not add a rule for the test.
2. To simulate a roster change without reading VRChat logs, begin on different random topics. Then write and flush the same JSON line to both processes: `{"op":"topic","topic":"<fresh 32 random bytes as 64 lowercase hex digits>","generation":2}`. Use generation `1` for the initial topics. Do not save or publish the topics. Time the change to the first lookup result (`discovered`), open stream (`connected`), and matching `heartbeat` at **both** clients. An inbound connection need not produce a local lookup result. Rotate again: a heartbeat from the new generation can arrive over the existing connection without rediscovery.
3. Terminate only one check's helper, not the app. Verify its replacement rejoins and both clients receive fresh heartbeats. Where the owner can suspend/resume or change networks, record the last heartbeat before the interruption and the first current heartbeat after recovery. Label a paused process, a real system sleep, a reconnect to the same network, and a switch to a different network separately.
4. Send `{"op":"stop"}` or close stdin. Confirm both app and helper processes exit. Keep timeouts and failures in the trial count. A same-PC connection through a public lookup does not test traversal between home networks. Do not infer VRChat eligibility, transcript delivery, or a change to Peer routing from this check.

**Small-group originals ([#498](https://github.com/kapitalismho/PuriPuly-heart/issues/498), milestone 2):** Use `PYTHONPATH=src python -m pytest -s tests/integration/test_p2p_runtime.py` with the locked project Python. Stage the pinned helper under `build/p2p` or set `PURI_TEST_P2P_STAGE` to the matching stage. Use synthetic room logs, recorded or synthesized speech, a private test DHT, and owned translation and OSC endpoints. Never use a real room, a public topic or a provider key for the offline test. For desktop presentation, supply a matching development client (`FLET_VIEW_PATH`) and a new `PURI_TEST_P2P_DESKTOP` evidence directory.

Follow one native Self final through the receiver's translation request, caption and new context. Compare a retransmitted ID with two different IDs carrying identical text. Interrupt a connection: check that new input comes from game audio, not both routes. Move rooms with a Gemini result pending: the old result still belongs to local Self, never to the next group. Confirm a fresh authorized session actually delivers before calling it recovered. An OSC receipt proves delivery to the sink, not display in VRChat; a scripted Gemini event does not measure real fragment frequency or recovery time.

## Captions and output

For wrapping or clipping, submit long known [manual text](cli.md#manual-text) through the changed output path and inspect the text at the intended destination. Send a correction or clear it when revision order matters. The same turn can succeed on the Dashboard and fail on the headset. A packet at a local [OSC](vrchat-osc.md) receiver establishes packet order, not how long the game displayed the message.

**Caption startup on Windows:** With VR selected and SteamVR stopped, enable captions. Check the fallback notice and the desktop window, then submit distinct manual text. Time the first visible window, the first readable new caption, and `overlay status` → `output.presentation_ready` separately; the notice is not READY. Compare with Desktop selected. Check that fallback left the saved target at VR, disable captions, then enable again with SteamVR running to exercise native startup.

To check interruption, click Captions on and then off in the Dashboard. Confirm in the overlay log that OFF reached the owner in `starting`, never transitioned to `connected`, and finished `off` with no overlay window or renderer. An OFF request queued behind a completed enable checks ordinary shutdown instead.

For a stale SteamVR caption, distinguish the current Python revision, the texture the [native renderer](../native/overlay/README.md) submitted, and the physical display. Match capture/readback windows to submissions when comparing frames; a read spanning later work cannot identify the first submission. For History, revise one row while reading an older one and observe both its content and the reader's scroll position. The optional [History timing probe](../scripts/trace_history_entry.py) measures handler and scroll replies on a fresh source launch, not mouse release to visible pixels.

To separate a SteamVR-version regression in support logs, read the persisted `[Overlay] runtime_state` line. `steamvr_scene_app` reflects SteamVR scene focus (`present` with VRChat launched through SteamVR, `absent` without a SteamVR scene application), not headset visibility; `steamvr_version` should match SteamVR's settings or `vrserver.txt`, and `unknown` means no numeric version was reported.

## Image translation

To verify the complete photo path, offer a newly captured synthetic image, pull to authorize it, and follow that photo/attempt to the translated headset card. The [watcher](../src/puripuly_heart/core/photo/capture.py) establishes acquisition; the provider request establishes upload; the headset shows masking, text placement and legibility. They require different inputs and permissions. To check renderer recovery rather than provider quality, hold one request across a renderer change and count submissions for that same attempt.

To check photo translation OFF on Windows, use disposable photo and camera-log directories, the real directory watcher, and an eligible synthetic route. With the feature ON, confirm the watcher has indexed the initial files. Wait for OFF to finish, create a PNG, then enable the feature and wait for ON to finish. Neither the initial files nor the photo made while OFF should produce an offer. Create a fresh PNG, then append a `[VRC Camera] Took screenshot to:` line with its absolute path to the current log: the two signals should yield one offer without a pull or upload. For an OFF-memory comparison, keep the **same owner alive** and compare retained allocations after OFF with empty and populated folders. Empty watcher tables alone are insufficient: a failed scan or notifications arriving during shutdown can retain paths elsewhere. Measuring after process exit cannot distinguish any of these cases.

When only pixels are in question, the [offline renderer](../native/overlay/README.md#offline-rendering) compares supplied images and blocks without a provider or headset. For a provider comparison, reuse the prepared JPEG, language and instructions and inspect the resulting composites, not just whether the boxes parsed. The [paired provider experiment](https://github.com/kapitalismho/PuriPuly-heart/issues/562) separates provider timing, validated blocks and native presentation.

Translated text uses the bundled Noto face for the photo's target language; characters it lacks go to the bundled Noto face for their script, then to system fonts. In an offline job, set the optional `target_language` field to the translation's language; without it, Han, kana and Hangul text uses the CJK face for the Windows display language (Korean otherwise) and other text starts from Noto Sans. `metadata.json` records the base `font` family and source of the first drawn block, not the faces that filled missing characters. Run the job from a disposable stage when the claim is about what an installed app finds: the renderer prefers `app/puripuly_heart/data/fonts` beside its executable, falls back to `puripuly_heart/data/fonts` when that set is incomplete, and keeps the faces it could load.

## Chatbot

For a settings tool change, ask Puri for a concrete caption change in the Agent tab. Compare the proposed change with the request, approve it, inspect the terminal tool result and effective setting, then send text through the affected caption surface. Declining before approval exercises a different path from cancelling after commit. A plausible assistant reply alone establishes neither result.

For a support report, use a disposable profile and a local receiver, not the public support endpoint. In the Agent tab, check that the offer sends nothing before the click. Return a wrong ticket: the card should offer a retry, and only clicking it should resend the same ticket and bundle. Then return the matching ticket and interrupt the local confirmation (for example, fail its translation). Check the actual ticket in the conversation, no retry button, and no extra upload. A stored bundle alone does not prove the user saw the receipt.

Use the [chatbot benchmark](../benchmarks/chatbot/README.md) to separate controlled application/tool wiring from live-model and calibration questions. For a service change, match an installation's [Broker](../services/broker/README.md) token exchange to its authenticated [Relay](../services/agent-relay/README.md) stream; a public health response shows reachability only. The GUI and the destination of the tool effect remain separate observations.

**Installation-proof cutover:** Use disposable source-app profiles and an isolated Broker/D1 with the candidate migrations and `webcrypto_modern_algorithms`. Use the Broker CI's Node 24 LTS for proof-generating probes. Before starting each host, save `intent.translation.openrouter_broker_base_url` pointing to the isolated Broker. The agent-only Broker override is not enough to authorize rotation or redirect managed issuance; clear it or match the saved URL. Point the agent Relay override to the isolated `/v1/respond`. Use permitted source loopback mode for HTTP. Check routing with a successful token-to-Relay control; a rejected registration must not reach Relay.

Compare a fresh installation, a previously bound Ed25519 client, and a never-bound legacy client. Only the first enrolls with ML-DSA-44; the bound client can refresh, while the never-bound client cannot enroll through token, trial or Discord. Upgrade the bound profile and interrupt rotation after the Broker commits. After restart, verify the same installation ID, entitlements and managed credentials, a fresh successful new-key proof and a rejected old-key proof. An existing bearer does not test the new proof. Check pending trial release or Discord delivery/ACK across the cutover. See the [migration policy](https://github.com/kapitalismho/PuriPuly-heart/blob/817040b5db430fb048cd15e8e7a58782b1203236/audits/issue-567/migration.md) and [connected observations](https://github.com/kapitalismho/PuriPuly-heart/blob/817040b5db430fb048cd15e8e7a58782b1203236/audits/issue-567/connected.md) for rollout order, recovery, and which checks used the app. An Ed25519-only rollback would lock out installations that have already rotated.

## Build and packaging checks

A source checkout can succeed using a DLL, font, model or prompt that the installed app cannot find. For a distribution change, use a disposable copy of the stage and follow the loaded resource back to that copy. With an optional or missing dependency, compare a fresh process with and without that resource. The [release evidence checks](../tests/release_evidence/) and [resource layout](../src/puripuly_heart/runtime_layout.py) provide starting points. The [Native Release workflow](../.github/workflows/release-native.yml) builds the verified tag and stages a draft; [publication](../.github/CONTRIBUTING.md#releases) is a separate action.

**Model repair:** In a disposable profile, interrupt a GigaAM v4 download and check that the model is unavailable until a verified retry completes. Also try a complete pinned GGUF beside a missing or malformed receipt. Repair should recover it, but must not replace a receipt identifying another model or delete a file you added. Move the foreign file aside and retry.

**Interrupted Qwen and Gemma downloads:** Stop the app mid-transfer and restart against the same isolated model folder. Inspect before downloading: startup should reclaim an abandoned partial without fetching weights and leave live workers and unrelated files alone. After a live worker exits, retry in the same session with just enough space *after* reclaiming the partial. Inject that boundary rather than filling a disk. Verify the new download; a source-host run does not qualify a signed installation.

For a GUI renderer claim, capture stderr from the GUI process itself (the Flet child on a source run), identify the loaded `flutter_windows.dll`, and observe that same process displaying the Dashboard. Isolate Flet storage as well as product settings; Windows default data lookup needs `AppData\Roaming` under a disposable `USERPROFILE`.

For packaged SoXR, the [load probe](../src/puripuly_heart/app/soxr_runtime_check.py) reports which extension and private DLL the staged process used. Source reconstruction is a different claim: use the shipped bundle and [third-party notice](../src/puripuly_heart/data/THIRD_PARTY_NOTICES.txt), rebuild offline, replace the sibling DLL in an isolated stage and compare the same streaming/flush input. Neither check measures audio acquisition.

**Packaged Broker TLS:** Use the installed Broker client and its ordinary CA/proxy route to fetch `https://puripuly-broker.salee.sarl/cdn-cgi/trace` without credentials. Record the package, Python `ssl` backend and route; retain only `h`, `tls`, and `kex` from the response. `kex` describes the connection into Cloudflare. On a TLS-inspecting proxy it may not describe the app socket; report that group as unknown unless independently observed. A cipher name or the crypto wheel version alone does not establish the negotiated group. Keep the configured proxy and trust store in the path being measured.

## Compose, maintain, report

Compose areas only where the change crosses them. A missing speech caption needs one phrase followed from recognition to the actual destination. A layout-only change can enter later with prepared text. A Puri-driven settings change needs the tool's committed effect before a visible caption can be attributed to it.

In the result, distinguish the observed boundary from the next unobserved one: for example, “the replacement accepted the configured port and answered `osc status`; game display was not exercised.” That tells the next person where to continue without treating a missing headset, account, or device as a product failure.
