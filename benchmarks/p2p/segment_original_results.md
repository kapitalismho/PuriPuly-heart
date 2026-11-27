# #497: Direct Self segment vs. Peer original

**One of three scored public clips produced matching words on both routes. For “Yes, nine numbers,” the authenticated direct original arrived 731.7243 ms before Peer’s final.** Self matched and delivered all three scored clips. Peer produced a final for all three, but two differed from the public reference. Those two trials remain in the denominator and have no paired timing score. Both paths produced non-reference words on the separate route warm-up.

This was a source-text comparison only. It did not rerun or rescore the rejected VRChat acoustic-delay smoke, and no old acoustic lags or ASR timings enter the result. It changes neither #496 nor #498.

## Captured trials

Time is milliseconds on a single replay clock per trial, anchored to the original playback-start request. It is not time from the heard or estimated acoustic end.

| Public reference | Self segment final | Authenticated direct receipt | Peer final intake | Outcome |
|---|---:|---:|---:|---|
| ’Cause then we have got fifteen I think (warm-up) | 4,843.4190 | — | 5,191.0197 | Both non-reference; not scored |
| Yes, nine numbers. | 4,749.1954 | 4,749.9661 | 5,481.6904 | Matching pair; direct earlier by 731.7243 ms |
| So should we just change the design specification then? | 6,184.5318 | 6,185.7978 | 6,492.4841 | Self match, Peer non-reference; no lead scored |
| So you won’t need a button. (remaining distinct clip) | 4,661.7726 | 4,662.5163 | 5,044.8267 | Self match, Peer non-reference; no lead scored |

A paired score required one natural segment per route, the public reference words on both (ignoring case and punctuation), and exact authenticated receipt before cutoff. Non-reference words were not saved or sent. No scored final was missing, and none of the attempted clips was silently dropped. The last distinct fixture ran once in a fresh gated process to try to obtain a second matched pair; it did not replace either mismatch. The paired denominator was **1 timed match / 3 scored attempts**, not a win-rate estimate.

## Setup and boundaries

- Windows 11 build 26300, one Ryzen 7 9800X3D host; main-checkout Python 3.14.10 environment, Node 24.14.0, and worktree runtime at `a774c8031c7ef0eb81032071741f523df30cb249`. The main checkout supplied the verified Granite 5.0 470M Q8_0 model, revision `62f64d9d5ad35989b06caf199cafe7155944a22b`, and native worker build `0bfc2284399b4842990ed37f34ccc9ac`. Separate Self and Peer CPU workers used English and two inference threads each.
- The read-only `python -B -m benchmarks.p2p.voice_delay doctor` passed. Before and after every capture the same two confirmed VRChat profiles and process creation identities were checked, with no packaged Puri. Private-room and route confirmation came from the owner, not from process discovery. Only the normal 48 kHz VB-CABLE playback/reference and the listener’s verified B-process audio were used. No physical mic, desktop mix, or game automation. The unique public AMI clip identity was checked on each capture; no capture reported an invalid route or buffer storage drop. AMI IHM fixtures are CC BY 4.0.
- **Captured then paced, not live recognition during VRChat delivery.** Each route kept its measured `QueryPerformanceCounter` callback cadence and its offset to the same capture origin. The replay delivered the two buffered streams concurrently into production VAD and recognition. It did not independently anchor channels or convert the callbacks into calibrated sample or audible times. Maximum ingress lateness on the scored routes was 16.55 ms (rounded).
- Self sent its native audio-segment terminal, not a draft or the merged/closed Self turn. The receiving timestamp is Python’s observation of exact ID/text bytes after the authenticated receiver socket obtained them, including local IPC. Peer’s timestamp is its production final-original child intake, linked to the native response and capture epoch. The established Hyperswarm path was private loopback, with both Noise keys verified. Dependency tarballs came from the authorized HTTPS registry into an isolated temporary prefix; install-time integrity metadata and four pins were checked. There was no Internet text timing, remote listener, ASR/MT service call, translation, or caption observation.
- The bundled Smart Turn v3.2 CPU SHA-256 matched the shipped pin. Its live owner reached `ready` before capture in both runs; inference counts advanced without recorded late or busy outcomes. The matched capture sealed Peer after 800 ms of pause; the other three used 512 ms. The `endpoint_model: loading` segment field records the activation-ledger settings snapshot, not the owner’s live state at segment open or seal. It is not evidence that the compliant run used an unavailable-model fallback.
- A Windows local named-pipe bridge passed RAM-encoded PCM16 WAV to the unchanged native reader. A standalone full public decode succeeded, and both comparison processes required a successful two-owner, full-native-window public-only proof before capture. Those controls measured +297.2980 and +292.5605 ms for the same public fixture without VRChat. They are kept separate from scored captures. The comparison retained no PCM or unverified words. Generic structured-failure messages appeared without decoded codes; the retained outcome and cleanup records are the bounds of what was observed.

## Reproduction and retained evidence

The task-local runners are `segment_original_comparison.py` and `segment_original_pipe.py`. With the main checkout’s Python, prepared public data, model and worker, and the pinned private npm prefix described in [decision.md](decision.md), the invocation from the worktree was:

```bash
env -u NODE_OPTIONS -u NODE_PATH PYTHONPATH=src "$PY" -B -m benchmarks.p2p.segment_original_comparison \
  --deps-prefix "$PREFIX" --data-root "$MAIN/benchmarks/asr/data" \
  --app-model-root "$MAIN/benchmarks/asr/models" \
  --worker "$MAIN/build/asr_worker/PuriPulyHeartASRWorker.exe" \
  --profile-identity "$A_PID" "$A_CREATED" --profile-identity "$B_PID" "$B_CREATED"
```

The supplemental invocation added `--remaining-fixture-only`. The checked identities and room consent are specific to the original run; this procedure is not authorization to capture on another setup.

[Compact evidence JSONL](segment_original_evidence.jsonl) preserves both compliant process runs, including both public-only control rows and all four captured rows. Join an epoch by `(run, capture_epoch)`. Endpoint and ingress nanoseconds are relative to the row’s `replay_origin_ns`; raw capture nanoseconds and that origin are monotonic-clock values within their run. Segment stamps are already relative milliseconds. The remaining clip’s expected words and fixture hash are joined by fixture ID from the public manifest because the supplemental setup row listed the original three fixtures. The JSONL retains per-run component hashes and cleanup outcomes without process IDs, local paths or unrelated speech.

Both runs checked that the logical audio files and their owned directories did not remain (eight windows and four windows, respectively, including public controls). The capture routes, native runtimes, local relay and runner temp directories closed. A targeted exit check found no owned native workers still present, and the isolated npm prefix was removed and its absence checked. No unrelated temp files were inspected.

**Excluded: initial temp-WAV run.** The stock native bridge wrote transient WAVs for the public-clip-gated segments, violating the no-raw-on-disk boundary. This run is diagnostic only, has no rows in the compact evidence, and is not pooled with the compliant result. The completed decode scopes and runtime reported successful exit, but exact old temporary paths were not logged, so their deletion was not independently checked.

The one matched timing does not establish a result for other clips, speakers, hardware, or transport. The benchmark does not measure audible voice delay, WAN text delay, or when a listener sees a translation or caption.
