# #497: Six-clip original-text comparison

On the confirmed original VRChat setup, **one of six new clips matched the public words on both routes**. For that clip, the native Self original arrived over local P2P **368.1753 ms before** Peer’s matching final. The clean identical-PCM controls had **three matching pairs out of six**, with leads of +270.2773, +281.6384, and −0.3584 ms. The last is effectively a close race on this setup, though its observed sign favors Peer. The earlier “Yes, nine numbers” fixture was repeated separately: **+693.5806 ms** with VRChat and **+309.2888 ms** with clean PCM. These are observed timings for a small eligible subset, not a prediction or a win-rate estimate for real users.

[With the locked prespec](segment_original_panel_prespec.json), all six new English AMI clips and the anchor were attempted once in each arm: 14/14 scheduled attempts measured; no route-quality aborts, unattempted slots, replacements or retries. Every VRChat capture passed both public-clip identity checks, reported zero capture storage drops and closed. For the six new clips:

| Arm | Self: correct and received / non-reference / split | Peer: correct / non-reference / split | Matched pairs / scheduled | Descriptive first-final pairs / scheduled |
|---|---:|---:|---:|---:|
| VRChat captured then paced | 3 / 2 / 1 | 1 / 4 / 1 | 1 / 6 | 3 / 6 |
| Clean public PCM | 3 / 2 / 1 | 3 / 2 / 1 | 3 / 6 | 3 / 6 |

No measured row was categorized as empty, missing, or late; splits are not treated as single finals. A non-reference outcome is a word-token mismatch, not a diagnosis that a listener would find the words unusable. Neither non-reference wording nor PCM is retained. Self nonmatches were not sent. The secondary timing accepts an actual authenticated direct receipt and one genuine same-epoch Peer final of any wording. Direct receipt preceded all three such VRChat finals, but **two Peer finals contained different words**; the +792.6063 and +372.2555 ms secondary differences are not correct-text wins.

## Per-clip evidence

Positive lead means direct receipt preceded Peer final intake. Blank means ineligible; it does not mean equal time. The full nanosecond event stamps, native windows and segment seal stamps are in [the compact evidence](segment_original_panel_evidence.jsonl).

| Slot | Prespecified public reference | Arm | Self / Peer outcome | Send→receipt (ms) | Matched lead (ms) | First-final lead (ms) |
|---:|---|---|---|---:|---:|---:|
| 1 | IT'S A PLUS AND A MIN | clean | non-reference / non-reference | — | — | — |
| 1 | IT'S A PLUS AND A MIN | vrchat | non-reference / non-reference | — | — | — |
| 2 | WELL Y YOU BASICALLY SHAKE YOUR REMOTE AND THEN IT POWERS UP | vrchat | multiple/split / multiple/split | — | — | — |
| 2 | WELL Y YOU BASICALLY SHAKE YOUR REMOTE AND THEN IT POWERS UP | clean | multiple/split / multiple/split | — | — | — |
| 3 | SO MAYBE IT'S UH | clean | exact + received / exact | +0.750 | +270.277 | +270.277 |
| 3 | SO MAYBE IT'S UH | vrchat | exact + received / non-reference | +0.820 | — | +792.606 (different Peer words) |
| 4 | WELL I WOULDN'T DESIGN A TELEPHONE BUT | vrchat | exact + received / exact | +0.692 | +368.175 | +368.175 |
| 4 | WELL I WOULDN'T DESIGN A TELEPHONE BUT | clean | exact + received / exact | +0.963 | +281.638 | +281.638 |
| 5 | YEAH JUST JAZZ IT UP A BIT | clean | exact + received / exact | +1.162 | -0.358 | -0.358 |
| 5 | YEAH JUST JAZZ IT UP A BIT | vrchat | exact + received / non-reference | +1.362 | — | +372.255 (different Peer words) |
| 6 | THAT IS THE USE OF TRANSIST TRANSISTOR WE WHICH WE USE IN THE REMOTE CONTROLLER | vrchat | non-reference / non-reference | — | — | — |
| 6 | THAT IS THE USE OF TRANSIST TRANSISTOR WE WHICH WE USE IN THE REMOTE CONTROLLER | clean | non-reference / non-reference | — | — | — |
| 7 (anchor) | YES NINE NUMBERS | clean | exact + received / exact | +0.891 | +309.289 | +309.289 |
| 7 (anchor) | YES NINE NUMBERS | vrchat | exact + received / exact | +0.631 | +693.581 | +693.581 |

Only slot 4 and the separately reported anchor qualified in **both** arms. VRChat lead minus clean lead was **+86.5369 ms** for slot 4, and **+384.2918 ms** for the anchor. Neither difference estimates absolute VRChat voice delay or supplies a blanket correction: different delivered audio, VAD decisions, worker timing and host load can move either endpoint. The prior RAM-only comparison measured +731.7243 ms on the same anchor; the new replay is a repeat on this setup, not another new speech case. The previous comparison, nonconforming temporary-WAV run, and rejected acoustic D smoke were not pooled, replayed or used as offsets.

## Conditional extra text delay

For each primary matched lead, subtract **only** the assumed added one-way text delay beyond the measured loopback receipt. No loss, reconnect, changes to voice delivery, different words, or compute differences are modeled.

| Extra assumed one-way text delay | New VRChat wins/ties/losses (eligible) | New clean wins/ties/losses (eligible) | Repeat anchor VRChat | Repeat anchor clean |
|---:|---:|---:|---:|---:|
| +0 ms | 1/0/0 (1) | 2/0/1 (3) | 1/0/0 (1) | 1/0/0 (1) |
| +50 ms | 1/0/0 (1) | 2/0/1 (3) | 1/0/0 (1) | 1/0/0 (1) |
| +150 ms | 1/0/0 (1) | 2/0/1 (3) | 1/0/0 (1) | 1/0/0 (1) |
| +300 ms | 1/0/0 (1) | 0/0/3 (3) | 1/0/0 (1) | 1/0/0 (1) |

Break-even for slot 4 is +368.1753 ms extra text in the VRChat arm and +281.6384 ms in clean. Slot 3 clean crosses at +270.2773 ms; slot 5 clean already favors Peer and cannot tie by adding nonnegative text delay. The anchor crosses at +693.5806 ms VRChat and +309.2888 ms clean (only +9.2888 ms margin at the hypothetical +300 ms clean point). At +300 ms, the only new matched VRChat result still favors direct by +68.1753 ms while the two positive clean leads reverse. These are arithmetic counterfactuals, not plausible-latency measurements, probability estimates or evidence about WAN reachability.

## Probe boundaries and reproduction

- Worktree `issue-497`, `a774c8031c7ef0eb81032071741f523df30cb249`, no upstream, unrelated dirty changes preserved. Read-only inspection found #497 open, PuriPuly project **In progress**, and no PR with this branch as head. The existing #496 scope and #498 defer decision remain unchanged.
- The read-only doctor and capture-time checks verified the originally confirmed two process-creation identities, no packaged Puri, the same normal 48 kHz VB-CABLE pair and B-process-only capture. Private world, region, and game settings are **unknown**. No logs, user settings, secrets, game UI, physical mic or whole-desktop audio were used. Unique public-stimulus screening was a scoped route gate; no unheard-room or ambient-overlap guarantee follows. A failed gate would have stopped all later VRChat attempts and kept the skipped denominator while unblocked clean controls continued. No such stop fired.
- **Captured then paced**, not recognition live during game delivery. Concurrent Self and Peer production paths replayed two preserved QPC callback streams from the same original playback-request origin; clean controls received identical PCM in synchronized 10 ms packets, with zero injected delay. Arms alternated as written in the prespec. The maximum observed replay ingress lateness was 16.255 ms VRChat and 17.092 ms clean. Software callbacks are not calibrated sample clocks or audible arrival. Capture and actual decoding were sequential phases, so gaming load, CPU contention and capture scheduling can differ from live operation on two PCs.
- Real local Granite 5.0 470M Q8_0 English, two CPU recognizers and two threads per channel; Ryzen 7 9800X3D / Windows 11 build 26300, Python 3.14.10, Node 24.14.0. The local source recognizer, staged worker, model, shipped Smart Turn and VAD assets, scripts and dependency lock are hashed in the ledger. Smart Turn reached `ready`, advanced to 20 inferences, and recorded zero late/busy inferences. A public-only full-window RAM proof succeeded before any panel capture, with native windows of 2.804 s and 3.092 s and a +312.5457 ms lead; it is excluded from every scored count. No audio file was opened for those native windows: the unchanged reader consumed WAV bytes through a local Windows named pipe.
- Self was tapped at the native segment-final event, before merge/closure. Peer final intake was linked to the actual native reply and same capture epoch. Direct receipt verified exact segment ID/text bytes after the expected private loopback socket received them (including Python/Node IPC). The timed sends on panel rows took 0.6312–1.3623 ms to verified receipt. This was not WAN P2P, MT, caption rendering, or a packaged feature. The four pinned transport package versions and 61 HTTPS registry integrity entries were checked in an isolated install with no credentials or speech. The relay rejected non-owned destinations and checked both endpoint keys.
- The run completed and reported zero unbound events. Native capture, relay, both workers and runner temp directories closed; both owned worker PIDs were absent, 34 RAM windows had no residual files/directories, and the isolated npm prefix/cache was removed and its absence checked. Generic structured-failure console messages were emitted without decoded reasons; no stronger diagnostics claim is made. No unrelated processes or files were inspected for cleanup.

With the main checkout’s Python, prepared AMI data, Granite model and staged worker, and a fresh private npm prefix using the pinned procedure in [decision.md](decision.md), the worktree invocation was:

```bash
env -u NODE_OPTIONS -u NODE_PATH PYTHONPATH=src "$PY" -B -m benchmarks.p2p.segment_original_panel \
  --deps-prefix "$PREFIX" --data-root "$MAIN/benchmarks/asr/data" \
  --app-model-root "$MAIN/benchmarks/asr/models" \
  --worker "$MAIN/build/asr_worker/PuriPulyHeartASRWorker.exe" \
  --original-room-confirmed --profile-identity "$A_PID" "$A_CREATED" \
  --profile-identity "$B_PID" "$B_CREATED"
```

Without the room flag and both identities, the runner opens no live route and runs the complete public-only control panel. The example is not authorization to use changed sessions. In the evidence, `epoch` is the fixed schedule position; `capture_epoch` is the actual replay provenance. Endpoint and ingress timestamps are relative to `replay_origin_ns`; the logged VRChat capture timestamps are from the original QPC callback timeline. Segment seals use milliseconds on the same replay origin.

## Field correction: how to measure on two PCs

This sample is small and English/Granite-specific. It excludes other languages/providers, other speakers and durations, physical microphone and room acoustics, headset/desktop playout, representative cross-host gaming load, and overlap or changing real room mix. Prescreened public clips on one PC are not a quantified degree of real-world similarity. No new field run is part of this result.

For a field check, use **two consenting PCs on representative separate connections**, an authorized private room and a short known public clip under an explicit trial window. Pre-establish the authenticated P2P path. Feed A’s live Self path and send the actual native segment final immediately. Have B capture only the receiving game process and run its live production Peer path. **At B, timestamp both verified direct receipt and the natural Peer final intake on B’s one monotonic clock**, tie them to the same trial/window and clip, verify the exact received trial/segment ID and bytes and compare the public words. Retain missing, split and non-reference outcomes; do not turn them into matched timing wins. Do not subtract A’s and B’s clocks or halve RTT. A may separately report A-local seal-to-send diagnostics. Reverse direction only if hardware asymmetry matters for the target question. If audible timing is needed, that is a separate consented and calibrated output observation, not an inference from callbacks.

Only if the same words and endpoints remain comparable and other effects are small, an incremental approximation is **change in direct lead ≈ change in relative voice arrival − change in verified text delivery**. Both deltas are relative to the arm used as baseline. The captured VRChat arm **already includes** its own real game voice leg; do not add that leg again, use the rejected acoustic D values, or use clean-vs-captured lead as a universal delay. A production conclusion would also need representative connectivity, room/roster eligibility, recovery, and actual useful captions; this probe does not approve #498.
