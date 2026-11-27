# Probe: VRChat voice delay on one PC

Design for an executing agent. Investigation [#497](https://github.com/kapitalismho/PuriPuly-heart/issues/497); decision input for [#498](https://github.com/kapitalismho/PuriPuly-heart/issues/498). No app change, ASR, MT, P2P transport or paid call.

## Why one number is enough

The owner chose **segment dispatch** for direct originals: the sender sends each Self audio segment's recognizer final at its native terminal, without Self's merge wait. Receivers keep the #278/#356 Peer caption rules.

The frozen [source trace](draft_trace.json) already gives that dispatch time with no added voice delay. Compare `cases[].timing.self.segments[0].terminal_ms` with `cases[].arms.peer0[0].at_ms`:

| Input | Segment terminal | First Peer intake, +0 ms voice | Lead at D = 0 |
|---|---:|---:|---:|
| `nine-numbers` | 879 ms | 1,050 ms | +171 ms |
| `design-specification` | 1,026 ms | 920 ms | −106 ms |
| `continuation-832` (first clause) | −6,868 ms | −6,499 ms | +370 ms |

Positive favors direct. One ASR trace per input; these are offsets, not a distribution. Adding 300 ms to every Peer frame moved Peer intake by +293, +258 and +393 ms (`peer300`), so Peer shifts about one-for-one with voice delay. Therefore:

**short-speech lead ≈ offset above + D − one-way text delay over the internet**

where **D** is how much later the listener's Peer capture receives a speaker's audio through VRChat than the speaker's own capture receives it. D is the only missing term this probe measures. Text delay over the internet is not measured here; every +X ms of it subtracts X ms.

Reading guide, not a pass criterion: **at zero added text delay**, D above about 110 ms makes all three frozen inputs favor direct. Otherwise add the one-way text delay to that crossover. Neither a plausible D nor a modeled lead demonstrates a P2P win on the internet.

## Who does what

**Owner: no terminal, PID lookup, audio recording or timing is required.**

1. Use the installed VB-CABLE if its playback **CABLE Input** and recording **CABLE Output** endpoints are present. Only if missing: install from [VB-Audio](https://vb-audio.com/Cable/) and reboot as directed. Keep the normal Windows playback device; do not enable cable monitoring.
2. Exit Puri normally, including any source-mode instance. Open the speaker and listener desktop shortcuts if the agent has prepared them. Otherwise, from the installed Steam VRChat folder, start the **normal Steam desktop launcher** (`launch.exe --no-vr --profile=0`, then `launch.exe --no-vr --profile=1` on the checked installation). Leave Steam and Easy Anti-Cheat enabled. Sign in yourself with two distinct accounts. [Launch Options](https://docs.vrchat.com/docs/launch-options) · [Multiboxing and shared settings](https://wiki.vrchat.com/wiki/Multiboxing).
3. Use a quiet **Invite** instance containing only A and B. Face one another within 1 m. On **A**, use **CABLE Output** as the microphone and leave it transmitting (not push-to-talk while unfocused). On **B**, mute only the microphone; leave voice audible on normal headphones/speakers, never on the cable. Keep world music and other voices out of the recording.
4. Say **ready** when both are positioned and it is OK to play the public clips and capture these two routes. Optionally give the region, public world name and noise-suppression state in that same message; unknown is recorded as unknown. No account names, passwords, logs or invite URLs. Stop if another person enters or the route changes.

**Two-account login:** Steam can stay signed in once. A may use its usual login; B must choose **VRChat**, not the same Steam login, and sign in to a separate [VRChat account](https://vrchat.com/home/register). Do not link or merge accounts. Switch windows with Alt+Tab and check different display names. Friend the two accounts if needed. Only A creates the **Invite** instance; invite B from the friends list and accept in B's notifications. Check the **Here** list for exactly those two avatars. [Official Korean getting-started guide](https://wiki.vrchat.com/wiki/Getting_Started/ko) · [Instances](https://wiki.vrchat.com/wiki/Instances).

**Agent runbook (Windows, from this worktree).** Use the project's Python environment; there is no need to install an ASR model, configure a provider, or copy WAVs. In PowerShell, these commands use the main checkout's existing venv and verify the four prepared public clips against the checked-out manifest. `--data-root` overrides fixture discovery if necessary.

```powershell
$main = Split-Path (git rev-parse --path-format=absolute --git-common-dir)
$py = Join-Path $main '.venv/Scripts/python.exe'
& $py -B -m benchmarks.p2p.voice_delay doctor
# Only after the owner's private-room confirmation:
& $py -B -m benchmarks.p2p.voice_delay run --private-ready
```

`doctor` lists WASAPI endpoints, checks profiles, native capture availability, fixtures and the packaged Puri process. It never plays or records. A blocked preflight exits without starting the smoke. Profiles identify processes, not accounts, room eligibility or game microphone settings. The last three belong to the owner. Pass `--region`, `--world`, and `--noise-suppression on|off|unknown` when supplied. Do not automate the game, change system defaults, close user processes, or inspect login state.

Default: capture only B's **process**. If that cannot be acquired, never substitute the system mix or physical mic automatically. For `--path same_pc_loopback --device N`, the owner must first route **only B** to a dedicated output with no monitoring. For `--path device_mic --device N`, move B to the other device, close the local B client, select the intended physical PC mic, and obtain permission for room-mic capture. Use `doctor` with the chosen path/device to check it. Headphone output is unsuitable for the acoustic fallback.

## Capture

- **Stimuli.** Use the four [public clip IDs](../asr/p2p_fixtures.py) shared with `source_latency.py`, from the prepared ASR data (`benchmarks/asr/data/en/<id>.wav` in the main checkout, 16 kHz). Speech, not tones: VRChat noise suppression may remove synthetic signals. Resample to 48 kHz mono. Each trial plays 2 s of silence, the clip, then 3 s of silence to **CABLE Input**.
- **Reference stream: what A's microphone receives.** Capture **CABLE Output** as a WASAPI input at 48 kHz. This stands in for the speaker's Self capture.
- **Listener stream: what Puri's Peer would receive.** Capture B's process audio. Inspect only `VRChat.exe` command-line arguments for the explicit `--profile=1` token using `psutil`; WMI can return an empty command line for a running client. Require both explicit profiles, and recheck the process instances before each trial. Use the app's own process capture (`ProcTapProcessAudioCaptureFactory` in `src/puripuly_heart/core/audio/process_source.py`, 48 kHz stereo). If it cannot be loaded, the owner can route B to a dedicated output device and select PyAudioWPatch WASAPI loopback instead. Record which path was used.
- **One clock.** Stamp each delivered buffer on arrival with `time.perf_counter_ns()`; treat its last sample as having that stamp. Delivery is not the exact hardware time. The 10 ms analysis grid is not a 10 ms accuracy guarantee. Inspect both buffer sizes, gaps, drops and host scheduling before interpreting differences on the scale of a buffer.
- Raw audio stays in RAM for analysis; the runner does not save recordings. Keep the room and Windows audio route isolated even though the files contain metrics only.

## Measure each trial

Convert both streams to 16 kHz mono. Use 10 ms RMS frames. A frame is speech when it is within 30 dB of that stream's peak frame in the trial window.

- **End lag** (headline D): last speech frame in the listener stream minus last speech frame in the reference stream. Endpointing on both routes starts from speech end.
- **Onset lag:** the same for the first speech frame.
- **Correlation lag:** peak of the cross-correlation of the two RMS envelopes, over lags 0–3,000 ms. Report the ratio of the highest peak to the second-highest peak outside ±50 ms.

Reject a trial if the listener stream has no speech frame, or if the correlation peak ratio is below 1.5. Record the reason. If end lag and correlation lag differ by more than 100 ms, keep the trial and flag it. Noise suppression or gating may have changed the tail.

## How many trials

1. **Smoke (not scored):** play the third clip, the least ambiguous on a clean loopback with the specified correlation rule. Verify the known clip on both streams, plausible timing (0–3 s), intact capture and the owner's routing confirmation. Two matching waveforms alone cannot prove that B's output is absent from A's reference. If B never plays A, stop and diagnose before choosing a fallback.
2. **Stage 1:** five attempts (the four clips, then the first again). Wait at least 10 s between attempts. Keep every rejection. The 1.5 ratio can reject even an exact copy of a naturally repetitive clip; do not relax it to get a number.
   Offline calibration, not VRChat: exact copies of the four public clips gave peak ratios **1.285, 1.266, 1.537, 1.298**. Only the third clears 1.5 (1 of 5 stage-1 attempts in the ideal-copy control). A smoke with corroborated clip identity, intact edges and plausible lags may establish the route even if its correlation ratio alone is ambiguous. Its rejected timing never enters any median. If only one clip contributes, do not present the median as representative of VRChat speech.
3. **Stage 2:** the [owner's #497 policy](https://github.com/kapitalismho/PuriPuly-heart/issues/497#issuecomment-7214970163) allows automatic extension only for a stage-1 median end lag of **80–200 ms**, computed on accepted scored attempts. Run three more passes of four, with at least five minutes before each pass. A spread over 200 ms alone is reported for review, not an automatic extension. This is 5 or 17 scored attempts, plus one smoke, never 20 retries. Without accepted scored trials, report **no estimate**.

## Fallback: listener on a Quest or phone

Use this if two clients on one PC cannot pass voice. Feedback reports describe [voice problems with multiple client profiles](https://feedback.vrchat.com/open-beta/p/1002-voice-not-working-as-intended-with-multiple-client-profiles).

- B runs on a Quest or the phone app, logged in to the second account. A remains on the PC.
- Record B's speaker with the PC's physical microphone, about 30 cm away, on the same clock as the reference.
- The lag now includes the device's playout buffer and about 1 ms of air. It therefore overstates D, in direct's favor. Label every result from this path accordingly.

## Report

The command prints a fresh run directory (`%TEMP%/Puri-voice-delay/…`, or `--output-root`). `setup.json`, `voice_delay_trials.jsonl` and `results.md` keep the setup, per-attempt ledger and calculated report together. Interrupting the run preserves completed rows; no previous run is overwritten. Keep a failed smoke distinct from a completed experiment. After a real run, review the metrics before copying the selected ledger into this benchmark directory and adding its results here. Never combine different capture paths into one D.

- `benchmarks/p2p/voice_delay_trials.jsonl`, one row per trial: `clip_id`, `trial`, `stage`, `started_at` (local wall time), `path` (`same_pc_proctap`, `same_pc_loopback` or `device_mic`), `end_lag_ms`, `onset_lag_ms`, `xcorr_lag_ms`, `xcorr_peak_ratio`, `rejected` with reason, and buffer and gap counts.
- A **Results** section appended below. Include:
  - Setup facts: region, world, noise suppression, capture path, CPU and GPU.
  - Median, minimum and maximum of each lag.
  - The three-row lead table recomputed at the measured median D.
  - Rejections and flags.
  - Limitations. Both clients and both captures ran on one PC under combined load, which is not a real listener's PC. A same-desk round trip through the VRChat server is not a measurement of a remote listener.
- Do not post to GitHub or commit unless the owner asks.

## Not in scope

Internet text delay, recognition or translation quality, segmentation and hangover-decay effects, captions and screen timing, remote listeners, and any product change.

## Results: live two-client smoke, 2026-11-27

> **Superseded for D.** The [route panel](route_panel.md) measured D on the same setup from sample-count timelines: a median of 407 ms over 250 clips. The rejected smoke below is kept as recorded.

**The listener's VRChat process received the public speech clip in both attempts. Neither attempt established a scoreable voice delay.** The smoke gate correctly stopped before stage 1; no stage-1 or stage-2 trials ran. There is no accepted median, minimum, maximum or three-input P2P lead estimate. The [two original trial rows](voice_delay_trials.jsonl) are separate smoke runs, distinguished by `started_at`. Recordings were not saved.

The owner confirmed that just the two accounts were in the private instance. Preflight found the original `--profile=0` and `--profile=1` VRChat processes, the 48 kHz VB-CABLE reference, and no packaged Puri process. Capture used `same_pc_proctap` for B, not a system mix or physical microphone. Ryzen 7 9800X3D; Radeon RX 7900 XTX listed by Windows. Region, world, and noise-suppression setting were not supplied.

**Diagnostics on the same third AMI clip, not accepted timings:**

| Local start (+09:00) | Reference block | End difference | Onset difference | Envelope correlation lag | Peak ratio |
|---|---:|---:|---:|---:|---:|
| 19:13:38 | 20 ms | 420 ms | 570 ms | 420 ms | 1.390 |
| 19:17:04 | 10 ms | 380 ms | 540 ms | 370 ms | 1.367 |

In both attempts the reference and listener matched the known clip, with no second copy identified. Both failed `reference_clip_missing_boundary_coverage`: callback arrival times left too little uniquely timed reference audio around the speech boundary. That is not evidence the game dropped speech. The largest reference arrival gap beyond nominal cadence was about 12 ms in both attempts, versus under 2 ms for B. Neither capture reported storage drops. The envelope peak ratios also fell below the predeclared 1.5 scoring minimum. A score cannot be recovered by averaging the two rejected values.

The second attempt changed only the reference callback request to the cable's observed 10 ms shared-mode device period; 480-frame blocks actually arrived, but the timing coverage still failed. No further retries or threshold changes. Before another scored run, calibrate the reference capture's **sample times**, not just Python callback arrival, against a known relative delay and verify usable boundary coverage. These observations are one clip through two game clients on one PC; they do not measure WAN text delivery, remote playout, ASR, MT or captions.
