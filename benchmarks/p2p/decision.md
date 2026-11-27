# #497 — should Peer captions use a speaker's finalized Self original?

Investigation for [#496](https://github.com/kapitalismho/PuriPuly-heart/issues/496); decision input for [#498](https://github.com/kapitalismho/PuriPuly-heart/issues/498). No change to the app, provider settings, or deployed services.

For a fresh assessment, start with the [English evidence handoff](handoff.md). It separates original-text measurements, caption observations, real-world unknowns, and the historical recommendations recorded here.

**Decision: DEFER production #498; keep existing Peer recognition and translation.** Direct originals can advance a completed caption in an established session, but in the cutover-heavy replay they produced fewer readable captions overall. A private DHT carried data; it did not solve eligibility, coverage during transitions, or internet reachability. For the next feasibility check, start with topic discovery and a self-contained keyed invitation, not a deployed registry. Keep original-only delivery and immediate receiver MT; do not adopt a wait, race, prompt change or new translation service.

**Update, 2026-11-27:** The decision stays DEFER, and #498 is not authorized. Two of its reasons now have newer evidence:
- A same-PC VRChat capture measured a median voice-leg delay of 407 ms, and Peer recognition was less accurate than the speaker's own capture in every measured cell. See the [route panel](route_panel.md).
- Most of the replay's direct losses came from the receiver's transition rule, not from the transport. See the [transition follow-up](#when-does-sharing-improve-useful-captions).

The owner's design choices for a future implementation are listed under [owner design decisions](#owner-design-decisions-2026-11-27). Internet reachability remains unmeasured.

## Reproduce the offline experiment

From the repository root at the local `issue-497` result revision recorded on [#497](https://github.com/kapitalismho/PuriPuly-heart/issues/497):

```sh
python -m benchmarks.p2p.discovery
python -m benchmarks.p2p.activation
python -m benchmarks.p2p.delivery
```

The commands emit the replay data; they do not join VRChat or Discord, register with a Worker, or send a paid translation request. The three views answer different questions: how keys become available and sockets establish; when a receiver is entitled to switch; and what happens to matched speech on either side of that switch. They are not three independent samples of an end-to-end network session. Application baseline: `83b27db2477834bf36b47ea3d89f23999ca35e84`. The [#486 completion record](https://github.com/kapitalismho/PuriPuly-heart/issues/486#issuecomment-7103504782) points to local `72e736b935ced9d099f5511abf9fe769dbcce3f5`, confirmed present and not an ancestor of the baseline. No previous generation timing is a new measurement here.

## How do clients find each other?

The [discovery inputs](discovery.py) use five scenarios, each run with event-only HTTP, HTTP with renewals, topic-only discovery, and explicitly delivered keyed invitations. Start the listener before advertising. Serialize register-and-list per room: for simultaneous callers, the first can see an empty list and the second can dial the first. A successful connection still needs session/key checks and does not make the other client's Self pipeline ready.

| Simulated workload | What distinguished the policies |
|---|---|
| Two simultaneous starts, B initially unready | Both listeners due at 100 ms; HTTP selected the first key at 145 ms and established A–B at 265 ms. B's Self pipeline was unready until 1,700 ms. |
| Three platform members, C starts Puri at 8,200 ms, after lease expiry | No fresh platform join. Event-only HTTP still lacked A–C and B–C at 13,000 ms. Full mesh: sparse HTTP 8,465 ms, topic 8,770 ms, supplied invitations 8,420 ms. |
| C actually joins the platform after A–B coverage | The observed roster change restarted discovery. All policies connected C without replacing A–B. |
| Four members, outage and C sleeps/wakes with a new key | Three unaffected edges remained. Full mesh returned at 7,765 ms with event-only HTTP **after explicit retry**, 5,590 ms with renewals, 5,470 ms with topic, 5,620 ms with fresh invitation data. |
| Three members, rejected sessions/keys and persistent A–C transport block | B–C eventually opened. All four policies ended with two of three edges: no complete group at 8,000 ms. |

Times are coordinates on the synthetic scenario clock, not internet benchmarks. The JSON splits candidate observation, successful dial duration, physical link loss, observation of loss and reopen time for every pair; missing edges have null times. The comparison changes one discovery policy on the same arrivals/faults, not the NAT's behavior. An invitation supplies scope and listener keys without a Worker lookup; it does not make the key current or trusted. Require a live session/membership check and reject expired or rotated credentials; presentation is undecided.

Prefer topic-only **for the next test**, because it handled late startup in the fixture and worked on loopback without new hosted infrastructure. Nothing here proves its latency beats HTTP. If real-network observations justify HTTP assistance, register on listener readiness, roster/network change and recovery; renew leases *only while coverage is missing*, retry with capped backoff, and stop discovery traffic at observed coverage without closing sockets. Keep explicit retry/invitation after exhaustion. The compressed replay uses a 3 s lease, renews after 2.2 s, and backs off by 0.3/0.6/1.2/2.4 s; do not ship these test-clock values as a polling policy.

**Cap successful but fruitless searches too.** In a 24 s sensitivity replay with C absent, continuous sparse renewal used 24 Worker / 34 DO requests and left two live records. Four attempts per client per search episode used 8 / 11; both records expired at 7.810 s. When C instead started at 8.2 s, unlimited renewal connected automatically at 8.465 s; the capped policy did not. Retrying only on C could not resurrect the incumbents' records. A separate explicit retry by each participant at 18 s restored coverage at 18.165 s without replacing A–B (15 Worker requests versus 11 for unlimited renewal). If HTTP is pursued, choose the bounded policy, disclose the lost automatic discovery after exhaustion, and offer retry or self-contained invitation. Four attempts illustrates the tradeoff; it is not a product threshold.

## Remeasurement: when does the receiver have a final original?

**In the local speech replay, sending the speaker's final immediately did not reproduce the simulated speedup.** We timed until the receiving side had **text**, before translation. The speaker's recognizer can finish a draft before Puri closes the source turn. Dispatching that draft would measure a different feature.

One Windows host, warmed Granite CPU ASR (English, two threads) and an already authenticated, private Hyperswarm connection. We fed the same three frozen AMI IHM test excerpts in real time, three times each. One different clip warmed each pass. For Self, we timestamped the capture turn's `source_closed` event at the queue consumer and immediately sent its actual ID and text. Receipt required the other socket to receive the exact bytes. For Peer, we timestamped the existing final transcript event after the receiver's own endpointing and recognition. The Peer stream arrived in 32 ms frames **throughout** speech; adding a delay shifted every frame, not just the end. No condition replayed the whole sentence a second time after the speaker finished.

| Delay added to Peer audio | Direct original available (median) | Existing Peer final available (median) | Paired difference (direct minus Peer; positive = direct later) | Direct earlier |
|---|---:|---:|---:|---:|
| 0 ms | 1,238 ms | 908 ms | +359 ms | 0/9 |
| 300 ms | 1,238 ms | 1,204 ms | +57 ms | 3/9 |

Times start at the **same estimated acoustic-end sample** in each paced pass (the fixture's energy-based annotation), not at WAV EOF, a user's perceived last syllable, or the end of trailing silence. Differences are computed per clip/round *before* taking the median. The same nine Self sends are compared with both Peer delays; there were 27 scored passes over clips, not 27 different utterances. All had one nonempty natural final, and all paired transcripts agreed ignoring punctuation/case. The three wins at 300 ms were repetitions of one clip (184–193 ms earlier); this is not an estimated win rate for conversations.

**What took the time:** the median interval from the native Self recognition terminal to Puri's closed-source event was 409 ms. Sending the closed text to confirmed receiver receipt took only 0.50 ms on loopback (includes Python/Node IPC, not an internet transit estimate). Peer used its own Silero/Smart Turn endpointing; observed pause decisions were 512 or 800 ms. Moving its audio stream by 300 ms moved its final by a paired median of 298 ms. Thus actual voice delay changes the comparison, but cannot remove the sender's own time to finalize. This test replaced microphone and WASAPI input with paced PCM. We did **not** measure VRChat playout, cloud recognizers, translation, screen display, or an internet P2P route. The earlier 230 ms result below is a **synthetic final-caption comparison**, not an input to this measurement.

**Reproduce:** use the project Python environment and the [ASR benchmark's](../asr/README.md) prepared English audio, staged native worker and verified Granite model. Use the temporary pinned npm prefix from the [loopback procedure](#transport-prototype-two-clients-private-dht) below. Inside that subshell, after installing the packages, run the following with `DATA_ROOT`, `MODEL_ROOT`, and `ASR_WORKER` pointing to those assets:

```sh
env -u NODE_OPTIONS -u NODE_PATH python -B -m benchmarks.p2p.source_latency \
  --deps-prefix "$probe" --data-root "$DATA_ROOT" --app-model-root "$MODEL_ROOT" \
  --worker "$ASR_WORKER" --rounds 3
```

The JSONL output includes fixture IDs/hashes, ingress, natural segment seals, native terminal, draft/final, send/receipt observations, misses and paired results. Conditions ran serially in rotating order to avoid forcing two recognizers to contend on one CPU. The recorded run used Windows build 26300, Ryzen 7 9800X3D, Python 3.14.10, Node 24.14.0 and native worker build `0bfc2284399b4842990ed37f34ccc9ac`. Different devices, models, endpoint policies and networks can change the ordering.

The table records the run at `6d724f5c`: every final matched its native result and arrived over a second before that clip finished feeding, including the silence tail. The reproducer now traces the published turn to its originating capture segment and epoch so a late result cannot be scored as the next clip. A separate one-round check with the Peer passes first confirmed this linkage (12 natural finals including warm-ups, no unmatched finals, 0/3 and 1/3 direct wins). It is not pooled into the table.

## When can the listener read a translation of the Self draft?

This [follow-up experiment](https://github.com/kapitalismho/PuriPuly-heart/issues/497#issuecomment-7126466620) changes **when the original may be sent**, not who translates it. Self's recognizer has already produced a segment that Self can translate; Puri has not yet closed the speaker's whole turn. If the speaker resumes, the next draft can contain more words under the same turn ID. This is not a stream of recognizer tokens. The receiver starts its own English-to-Korean translation; a changed source supersedes the previous request, while closing an unchanged source does not start another.

**First caption and complete caption answer different questions.** A translation of the first clause can be useful before the end of a longer utterance; it is not a translation of the rest. A changed source can cost another translation request even if the superseded translation never appears. A separate caption for a second Peer speech segment is not a correction to the first caption.

**What ran.** [Source capture](draft_capture.py) paced public AMI IHM audio into the real Granite Self and Peer owners; [the frozen trace](draft_trace.json) contains their actual IDs, texts and timestamps. In the Self pass MT was disabled: the trigger was the primary speculative **eligibility** callback, not a measured provider response or a raw ASR partial. An authenticated loopback stream carried each eligible revision and the closure marker. Closed-only reuses the same received closure marker so it cannot benefit or suffer from a different ASR run. The Peer passes shifted **every** audio frame by either 0 or 300 ms and captured each natural final child's translation intake. ASR and receiver MT ran in separate phases, not concurrently on the same CPU.

Two controls were unchanged; one constructed continuation joins two public clips from the **same speaker** with 832 ms of silence. Self kept its normal 400 ms post-end grace. In the continuation, the receiver had “Yes, nine numbers.” 6.867 s **before the end of the whole sample**, the extended source 1.038 s after the end, and the unchanged closure at +1.441 s. Peer also recognized the first clause before the end, then split the rest into two more units. Its three sources differ slightly from Self's combined source; comparing requests or times is not a translation-quality comparison. Audio attribution: AMI Consortium, Carletta et al. (2005), CC BY 4.0; the fixture records the source IDs, hashes and synthetic gap. The first clip in the continuation is also one of the controls.

The [receiver](draft_receiver.py) released the captured events on a local monotonic clock and used Puri's Peer request preparation, a real loopback `LocalOpenAICompatibleLLMProvider`, and Peer output projection. All arms used the same model, target, default prompt, empty history and cache policy. Superseded work could finish but not publish. A benchmark sink forwarded distinct Korean results to the [actual Windows Desktop renderer](draft_screen.py); it bypassed the normal presenter's scheduling, expiry and source subtitles. Only the owned client window was sampled. A screen observation requires a different preceding frame and a match to a separately rendered reference scene; it bounds when that **rendered** caption appeared, not when a person read it.

**Observed first Korean caption on the Desktop client**, seconds from the estimated end of the whole recording. Negative means the caption appeared **before the receiver replay clock reached the captured audio's estimated end**. No audio played during the receiver replay. These are per-condition medians of four fresh MT runs, using the upper end of the first matching pixel read. First captions were confirmed in all 48 trials; matching reads bracketed visible updates within 8–21 ms.

| Audio input | Early Self original | Closed-only Self original | Existing Peer, no added audio delay | Existing Peer, +300 ms to every frame |
|---|---:|---:|---:|---:|
| “Yes, nine numbers.” | 5.56 s | 6.24 s | 5.59 s | 5.76 s |
| Design specification question | 5.71 s | 6.12 s | 5.83 s | 6.59 s |
| Two clauses with a pause | −2.71 s | +8.00 s | −2.03 s | −1.92 s |

**Did starting early help?** Pairing the same input and round *before* taking a median gives a different statistic than subtracting columns. Across the eight comparisons for the two unchanged inputs, early saved 0.89 s versus closed-only (7/8 earlier); it was **0.09 s later** than undelayed Peer (4/8 earlier), and **0.59 s earlier** than delayed Peer (6/8 earlier). Only 410–414 ms of translation head start came from skipping the unchanged closure wait. The rest of a displayed-time difference can include real model response and scheduling variation; it is not all time saved by the network.

**When speech resumed**, the first translated clause appeared 10.97 s earlier than waiting for the entire Self turn to close (paired median), but only **0.53 s earlier** than undelayed Peer and **0.55 s earlier** than delayed Peer: both Peer streams also recognized the first clause during speech. Early Self replaced the caption **once in each of four runs**. Its final translation appeared at +7.23 s versus +8.00 s closed-only (per-arm screen medians). Neither is the time at which the first clause appeared.

**Coverage and work.** All 68 scored requests returned HTTP 200 with zero cached prompt tokens; the output sink received a Korean translation of every committed ASR source in all 48 trials. Early started 16 receiver requests, closed-only 12, and each Peer condition 20. The four additional early requests over closed-only were for the four changed sources; none of the 12 unchanged closure markers triggered another request. All four preview replacements were visible. For the continuation, each Peer run delivered the short third unit before the longer middle unit. The sink finished receiving all three at +10.02 s (no delay) and +9.70 s (+300 ms), respectively, but **the complete Peer caption was not established on screen**. Only 60/68 distinct translated updates changed the measured pixels: in all eight continuation Peer runs the late middle update did not change the two-slot scene. In a separate round-one legibility check, both long Self finals were readable in full. Removing the two occupied Peer slots revealed the full middle translation; this was an omission in the benchmark viewport, not proof of a stock presenter bug. Nor does translating every ASR unit establish word-perfect Peer recognition or translation quality.

[Per-trial receiver evidence](draft_observations.jsonl) retains the submitted source, actual Korean outputs, request timings and cached/output token counts, pixel bounds or reasons a scene did not change, and publication order. The preceding callbacks and native segment evidence are in the [source trace](draft_trace.json). This is a **local two-stage capture and timed replay**, not live conversation over VRChat, audible playout, internet one-way latency, monitor scanout, or a measured speedup for all speech. **Decision stays DEFER for production.** Early dispatch removes a real wait and can be useful, at the cost of sharing revisable text and sometimes translating twice.

**Reproduce.** In the project Python environment with this checkout's `src` on `PYTHONPATH`, use the frozen trace below or recapture to a separate file. Recapture needs the same ASR assets and private npm prefix as the [final-original probe](#remeasurement-when-does-the-receiver-have-a-final-original).

```sh
env -u NODE_OPTIONS -u NODE_PATH python -B -m benchmarks.p2p.draft_capture \
  --deps-prefix "$probe" --data-root "$DATA_ROOT" --app-model-root "$MODEL_ROOT" \
  --worker "$ASR_WORKER" --output "$TMPDIR/new-draft-trace.json"
```

For MT, start an **owned, offline** llama.cpp b11537 server on an unused loopback port (no API key, external provider or fallback). Use the [E4B CPU/MTP launch profile](../../src/puripuly_heart/core/local_translation/runtime_profile.py) with 4 generation threads, 12 batch threads and 1 draft thread, three slots and 4,608 total context. Model: Gemma 4 E4B IT QAT UD Q4_K_XL + MTP, revision `8c5a9e4fd5482e2be20fe0bf013b4c262a8f4265`. Replace `--cache-prompt` with `--no-cache-prompt --cache-ram 0 --cache-reuse 0 --no-cache-idle-slots --ctx-checkpoints 0 --no-kv-unified`; do not set a slot-save path. Stage a matching Flet Desktop client on Windows (`FLET_VIEW_PATH` may point to its executable directory).

```sh
env -u PURIPULY_HEART_PROMPTS_DIR python -B -m benchmarks.p2p.draft_receiver --trace benchmarks/p2p/draft_trace.json \
  --base-url "http://127.0.0.1:$PORT/v1" --model puripuly-gemma-4-e4b-q4 \
  --rounds 4 --screen > draft-caption-results.jsonl
```

One round is a quick smoke check. Four rounds rotate each arm through each position per case; they repeat the **same source timing** rather than adding independent conversations. Request sampling uses temperature 0.6 without a fixed seed; output length and generation time can differ on the same source. Omitting `--screen` measures publication, not pixels. `--controlled` is a separate routing/accounting check without real MT; its outputs do not belong in timing results.

## When does sharing improve useful captions?

One receiver and two overlapping speakers in the same four-person activation fixture; the fourth is idle. [Delivery inputs and event ledger](delivery.py) retain 18 speech units across startup, two mode changes and one room change. Five synthetic source rows were recovered from `72e736b9:benchmarks/translation/cases.json`: `pr472-n1` (same words, different senders), `dev-address-1/2` (controlled source-only history), `decision-caption-1` and `decision-caption-continuation` (prefix vs final). No harness fork or live model invocation was needed; no translation-quality or ASR-accuracy gain was measured. Fixed source units, matched per-unit receiver MT service times, no provider queue, and no change of prompt, target, or history policy between arms.

| Policy | Readable / 18 | Source end → first readable p50/p95 (ms) | Full MT / 18 | Source end → full publication p50/p95 (ms) | MT starts: sender + receiver |
|---|---:|---:|---:|---:|---:|
| Existing Peer | 16 | 830 / 860 | 15 | 840 / 860 | 12 + 16 |
| Direct original; start receiver MT now | 10 | 620 / 830 | 9 | 620 / 830 | 12 + 15 |
| Reuse only if already received | 10 | 590 / 830 | 9 | 620 / 830 | 12 + 14 |
| Wait up to 120 ms then fall back | 10 | 420 / 830 | 9 | 420 / 830 | 12 + 9 |
| Race an available sender translation with receiver MT | 10 | 420 / 830 | 9 | 420 / 830 | 12 + 14 |

Distributions are conditional on actual modeled publications; the adjacent counts include every miss. “Readable” means a nonempty modeled overlay update, including a source-only fallback; “full” requires the final committed revision's translation. These are small event fixtures, not estimates of population percentiles. The JSON records source end, Self commitments/revisions, send, receive, individual MT starts/completions, and both publication times, rather than imputing a latency to a lost result.

Of the 13 units captured while direct, only seven have full translations on **both** paths; immediate direct wins by a paired median of 230 ms there. Across all 18, three units spanned a cutoff and were omitted (690 ms of speech, longest 310 ms), four lost their final publication to stale in-flight work, one original was lost, and one MT failure delivered only the source. These are unit outcomes, not counts of individual rejected callbacks. Existing Peer lost three full results including its own room cutoff. Do not call the lower conditional median a net improvement. In a separate one-unit cloud Peer preview control, the direct final was 270 ms earlier but the existing Peer prefix was readable **1,490 ms earlier**. A finalized original cannot stream words not yet committed.

**Transition policy for a future trial:** pin an utterance to one session, route and generation. Recheck authority at MT admission, caption and new-context publication; retire older revisions under the same identity. Omit an open unit that straddles a cutoff, discard stale async results and resume on fresh speech. Do not backfill missed speech through the other ASR route or quietly switch per utterance on a packet loss. The bound is the already-open unit per stream and abandoned outstanding work, not a guaranteed time limit of 310 ms. Retain sender key, sender run, utterance and revision; legacy mixed audio has no corresponding authenticated speaker ID. Never re-originate received speech.

**Follow-up, 2026-11-27: most direct losses came from that transition rule, not from the transport.** Of the 8 units immediate direct lost:
- 3 spanned a cutoff and were omitted by rule;
- 4 were in-flight work discarded at a generation change;
- 1 was a scripted lost packet just before B's connection loss.

None reflects a measured network failure. [delivery_handoff.py](delivery_handoff.py) replays the same fixture and changes only the receiver's rule. Sender authorization, cutoff-spanning non-dispatch and the room cutoff are unchanged.

```sh
python -m benchmarks.p2p.delivery_handoff
```

| Receiver transition rule | Readable / 18 | Full / 18 | Source end → full p50 / p95 (ms) | Paired vs Peer, full (all) | Receiver MT starts |
|---|---:|---:|---:|---:|---:|
| Existing Peer | 16 | 15 | 840 / 860 | — | 16 |
| `pinned` (rule above) | 10 | 9 | 620 / 830 | −220 ms (9/18) | 15 |
| `drain`: within a session, work keeps its capture scope after a generation change | 14 | 13 | 640 / 830 | −200 ms (13/18) | 16 |
| `drain_shadow`: drain, plus warm receiver Peer for direct-captured units that span a cutoff | 15 | 14 | 640 / 840 | −200 ms (14/18) | 17 |

What each rule recovered:
- `drain` recovered `startup`, `join_edge`, `rollback_result` and `legacy_inflight`.
- `drain_shadow` also recovered `rollback_edge`.

What is still missing under `drain_shadow`:
- `lost_original`, the only unit Peer keeps that direct does not. It needs a loss-recovery rule.
- `room_result` and `room_edge`, which Peer also loses at the room cutoff.

What did not change:
- Caption duplicates and duplicate semantic admissions stayed at 0.
- Direct admissions during the fixture's actual-unsafe windows were unchanged at 2/2/2/1/2. Draining only finishes work already admitted in the same session; it sends nothing.
- The old-generation packet in the asymmetric control was still rejected.

Costs:
- `drain_shadow` keeps receiver recognition running during direct, so it gives up any receiver ASR saving.
- It assumes the receiver can tell that a unit spanned the cutoff. With roughly 0.4 s of voice delay and separate VADs, the sender and receiver can disagree near the boundary. That can duplicate or drop a unit and is not modeled here.

The main table mirrors the receiver's epoch at sender capture. A separate asymmetric case delays the receiver-issued generation at the sender: a generation-1 packet reaching generation 3 triggered no MT, caption or context admission, and a fresh generation-3 unit translated at 6,110 ms. The receiver compares tags, not timestamps from another device. A pre-commit Self MT start in the comparison uses an already-available provisional input; only an exact match to the later committed source and request can be reused.

**Observation lag leaks through a correct generation gate.** Across the measured policies the replay accepted zero wrong-route/stale admissions relative to the receiver's *observed* state and no duplicate semantic writes. But while the actual group was unsafe and A did not yet know, immediate direct admitted **2 translation inputs, 2 MT starts, 2 results, 1 caption and 2 new-context writes**; bounded wait admitted 2/1/1/1/2 respectively. Existing Peer made no direct admissions. For example, after the actual room move, B's original entered MT and context at 6,860 ms; the result was selected at 6,990 ms, but its caption was rejected at the observed 7,000 ms cutoff. Guarding the overlay did not undo the earlier context write. These are counts of exposure, not certification of complete membership. Do not ship automatic activation without resolving the binding and observation boundary.

**Translation selection:** dispatch the canonical original at Self commitment regardless of MT. Only an already-produced result for the same authorized session, sender/run, original and revision can be considered. Require equivalent effective source and target languages, model/profile, prompt, visible context, speaker/style and options. A different receiver provider, scene, history or prompt override is a miss, not a reason to change the user's settings. Compare the actual request inputs before adopting reuse; the positive matches here are controlled, not evidence that production Self and Peer requests match. See the [request owner](../../src/puripuly_heart/core/orchestrator/translation_request.py), [Peer caption owner](../../src/puripuly_heart/core/orchestrator/peer_caption.py) and [Self translation owner](../../src/puripuly_heart/core/orchestrator/self_translation_channel.py). [#489](https://github.com/kapitalismho/PuriPuly-heart/issues/489) concerns prior history, not reuse of this turn.

Revisions are checked at both ends. In the `repair` control, revision 1's MT finished at 2,430 ms, after revision 2 committed at 2,400 ms: charge that call but do not send its result, even if the receiver never gets revision 2. Separately, a revision-1 result valid at send time but received after revision 2 was rejected by the receiver. An unknown newer original cannot be deduced from silence; no lossless revision guarantee is claimed.

Ready-only saved one receiver start in this fixture. Waiting started six fewer receiver calls than original-only, but only **four** were replaced by valid Self results; two were retired before their delayed starts. Missing or incompatible results cost an otherwise unnecessary wait. Racing improved a late unit by 120 ms but still paid for its receiver start; count unsuccessful, superseded and losing calls. If production compatibility is ever demonstrated, test ready-only first. No new sender translations should be started for other participants.

## Can a client switch safely on what it actually knows?

In the four-person shared fixture, receiver A moves from legacy to direct at 1,000 ms, back to legacy at 4,000, direct at 5,500, then into a new room on legacy at 7,000. Delivery consumes these transitions. Candidate lookup, socket authentication, session admission and an eligible *observed* group are four different events. Keep healthy sockets while inactive; resume only after complete current eligibility stabilizes. Silence is not a failed Self pipeline.

The eleven activation scenarios expose the difference between fail-closed **after observation** and omniscience. A fifth arrival leaves 150 ms of still-active routing; a same-count nonparticipant replacement leaves 200 ms. With a lost failure update, B is unhealthy for 1,800 ms before its last readiness lease expires. In the shared fixture, A still authorizes an outbound publication 100 ms after moving rooms, before learning of the move; the old session/generation is rejected at observation. The input's 500 ms stabilization, 2,500 ms readiness TTL and 3,500 ms roster TTL are illustrative, not measured bounds or production settings. Reduce the blind window with trustworthy revocation/freshness evidence, not textual deduplication.

For VRChat the eligible types are Friends+, Friends, Invite+ and Invite, with **all** 2–4 actual participants represented. The replay rejects a public instance even with a manual invitation, an incomplete or stale roster, and unverified bindings. In the Discord fixture, B stops sharing and resumes on the same open link; A keeps the group's confirmation. Changing registered membership or starting a new Puri session requires reconfirmation. A native call change in the fixture went unobserved for the whole 300 ms interval; without user action that blind interval need not be bounded.

After losing B1, A accepted B2 only with fresh authenticated binding, readiness and stabilization (direct resumed at 1,600 ms); competing live bindings forced fallback. After ABCD shrank to ABC, the smaller complete group resumed at 1,450 ms without reconnecting B or C. A newer observation of the unchanged room also superseded a delayed report of a different room; fresh work proceeded in the current generation.

## Transport prototype: two clients, private DHT

Could a keyed invitation actually open a connection without a Worker, and could ordinary topic discovery be stopped without breaking a working stream? On Windows x64, Node 24.14.0, npm 10.9.4, the [probe](transport.cjs) used one private loopback bootstrapper and two peers per case. Both the keyed `joinPeer` and topic-only paths authenticated the expected Noise key **at both ends** and delivered all 32 synthetic nonce bytes. After both topic subscriptions were removed, a fresh nonce arrived over the same sockets. This is an actual local socket observation, not a simulated millisecond result. There was no registry, transcript, public bootstrap, platform-account proof, packaged helper or internet route. Leaving the topic did not stop the underlying DHT.

Optional Bash reproduction (Windows with Node/npm and access to the npm registry for installation only):

```sh
(
  probe=$(mktemp -d) || exit 1
  trap 'rm -rf -- "$probe"' EXIT
  touch "$probe/empty.npmrc" "$probe/global.npmrc"
  (cd "$probe" && npm install --prefix "$probe" \
    --userconfig "$probe/empty.npmrc" --globalconfig "$probe/global.npmrc" \
    --registry https://registry.npmjs.org/ --cache "$probe/cache" \
    --ignore-scripts --no-audit --no-fund --save-exact \
    hyperswarm@4.17.2 hyperdht@6.36.0 dht-rpc@6.28.0 udx-native@1.22.2) &&
  env -u NODE_OPTIONS -u NODE_PATH node benchmarks/p2p/transport.cjs "$probe"
)
```

The probe checks these versions, restricts bind and destination addresses to owned loopback sockets and rejects DNS. An ordinary nonpersistent seed and abrupt teardown were insufficient in initial probe setups; the observed run used `DHT.bootstrapper` and orderly stream shutdown. This checkout does not ship Hyperswarm or a Node/Bare host. See [Hyperswarm](https://github.com/holepunchto/hyperswarm/tree/v4.17.2) and [keyed HyperDHT connections](https://docs.pears.com/p2p/how-to/connect-to-peers/connect-two-peers-by-key-with-hyperdht/).

## What does an HTTP registry cost?

The model is a short request to a Worker, one atomic register-and-list in a room-scoped SQLite Durable Object (DO), then direct client connections. **No chargeable request per caption and no permanently active DO per room.** Count event-driven retries even when they find no peer; count expiry cleanup even after everyone leaves. DHT-only and self-contained invitations have no Puri registry charge, not zero client/network work.

| Simulated HTTP workload | Client attempts | Worker requests | DO register + alarm requests | DO active-window union (ms) | Rows examined (list + alarm) | Upserts + deletes + alarm sets | Retention (row-ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A/B simultaneous, either policy, 6.5 s | 2 | 2 | 2 + 1 | 7 | 3 + 2 | 2 + 2 + 1 | 6,000 |
| C starts late, sparse renew, 13 s | 11 | 11 | 11 + 5 | 40 | 22 + 10 | 11 + 3 + 5 | 22,870 |
| Four-person outage, event-only, 13 s | 12 | 11 | 11 + 3 | 21 | 32 + 11 | 11 + 8 + 3 | 30,300 |
| Same outage, sparse renew, 13 s | 20 | 17 | 11 + 4 | 28 | 32 + 14 | 11 + 8 + 4 | 30,300 |

The 20 attempts are four listener starts, three observed losses, one wake, nine backoff retries and three renewals. Three failed before Worker ingress; another six did not reach the DO. At the assumed 5 ms register and 2 ms alarm windows, the last row's 28 ms union would be 0.003584 GB-s **if only those windows were billable**. Row reads/writes are a logical scan/upsert/cleanup model, not production disk counters. For `S` otherwise healthy two-person sessions of the first kind, extending the covered conversation by an hour adds no registry reads or requests: the projection is `2S` Worker requests and `3S` DO requests including expiry cleanup. For uncovered listeners, add one renewal per elapsed renewal interval per still-searching client plus the emitted join, recovery and retry events. An absent or blocked peer can keep that term growing with session length even when nobody speaks. Bound the search budget rather than maintaining an indefinite registry.

Client work is not free: the late-start fixture made 3 sparse-HTTP dials versus 3 topic dials **plus 25 modeled topic lookup rounds**. A fully connected four-person mesh retains six sockets, or three per client; a source may fan out an original to three peers. Subscription rounds, dials, open edge-ms and MT starts are countable here; they are not packets, bytes, CPU load or measured battery use. The app may avoid receiver ASR for a direct source; no CPU saving was measured.

Official [Workers](https://developers.cloudflare.com/workers/platform/pricing/), [DO](https://developers.cloudflare.com/durable-objects/platform/pricing/) and [lifecycle](https://developers.cloudflare.com/durable-objects/concepts/durable-object-lifecycle/) schedules checked 2026-11-24. USD, Workers Paid Standard ($5 account minimum), *account-wide*, per billing cycle:

| Meter | Included | Overage rate |
|---|---:|---:|
| Worker requests | 10 million | $0.30/million |
| Worker CPU | 30 million CPU-ms | $0.02/million CPU-ms |
| DO requests (including alarm invocations) | 1 million | $0.15/million |
| DO billable duration | 400,000 GB-s | $12.50/million GB-s |
| DO SQLite rows read | 25 billion | $0.001/million |
| DO SQLite rows written | 50 million | $1/million |
| DO SQLite disk | 5 GB-month | $0.20/GB-month |

One HTTP request can incur **both** a Worker and a DO request. A Worker-side failure before the DO call does not incur the latter. DO duration is 0.128 GB times billable wall seconds per active object, not CPU time and not the sum of overlapping intervals on the same object. A continuously billable object over 30 days alone would use 331,776 GB-s. Let it become hibernation-eligible between events; do not hold a timer, socket or outstanding task open to keep leases alive. Durable leases need storage. Logical expiry stops listing a key; physical deletion, alarm writes, indexes and platform retention are separate. [SQLite recovery history](https://developers.cloudflare.com/durable-objects/api/sqlite-storage-api/#point-in-time-recovery) can extend to 30 days; a short lease is not a promise of immediate physical erasure.

**Spare allowance is unknown.** The owner confirms an existing paid plan but has no usage figures; no authorized account-usage interface was available in this checkout. Do not substitute a $0 overage, a provider-usage report or the whole published allowance for remaining capacity. For any proposed number and mix of sessions, sum the replay event counts, then compute `bill(existing + proposed) − bill(existing)` for *each* meter over the same cycle, with Cloudflare's billing increments. If already outside the allowance, another billable million DO requests costs $0.15 independently of Worker request charges. CPU, actual billable duration, SQLite counters, disk footprint and any enabled observability are deployment measurements, not simulator timings. Before deployment check aggregate cycle usage and remaining demand in [Billing → Billable Usage](https://developers.cloudflare.com/billing/manage/billable-usage/); enforce a graceful client fallback at the budget limit. This investigation did not deploy a Worker.


## Owner design decisions, 2026-11-27

These are design inputs for a future #498, not approval to implement. They extend the [segment-dispatch policy](https://github.com/kapitalismho/PuriPuly-heart/issues/497#issuecomment-7214970163). Timer and buffer values are starting points, not measured bounds.

1. **Receiver transition rule: `drain`.** Within one session, admitted or in-flight work keeps the route it was captured on and finishes after a generation or route change. New units use the new route. Two rules are unchanged:
   - the sender does not dispatch after an observed change, or for a unit that spans the cutoff;
   - the room cutoff still discards work.

   The always-on receiver recognition of `drain_shadow` is not adopted.
2. **Heartbeat.** Each connected sender sends a small liveness message every 0.5 s. The receiver treats about 1 s without one as connection loss and falls back to Peer.
3. **Rewind on fallback.** While direct, the receiver keeps the latest **7 s** of VRChat audio in memory and runs no recognition on it. On fallback, it:
   - runs VAD over that buffer;
   - matches each speech segment, by time, to the originals it already received;
   - runs Peer recognition only on unmatched segments.

   A segment is not shown when its match is ambiguous, for example when it overlaps another direct speaker's received original. This covers two cases: originals lost in a dying connection, and direct-captured units that span the cutoff, which the sender never dispatches.

   A whole segment is recoverable only if its length plus about 1.35 s fits in the buffer. The 1.35 s is hangover, recognition and detection, minus the voice delay. In the route panel's natural windows with decay, that held for:
   - English: 29/31 segments, 81% of speech;
   - Japanese: 10/19 segments, 32% of speech.

   A segment that begins before the buffer is not shown.
4. **Participant relay for unreachable pairs.** When two participants cannot connect directly, for example because both are behind randomizing NATs, another participant in the same 3–4 person group relays their end-to-end encrypted stream as a blind relay. Our Workers still never carry content (#496). This does not help a two-person room, a group whose members all have randomizing NATs, or a participant whose UDP is blocked.

Only item 1 has been replayed. Items 2–4 are untested.

## What would change the decision?

- **Identity and eligibility:** exercise exact instance transitions, late startup, incomplete/stale roster and the full participant set in the running app. The current [snapshot](../../src/puripuly_heart/core/vrchat_scene.py) exposes status/count, not authenticated member-to-key bindings. The [tracker](../../src/puripuly_heart/core/vrchat_scene_tracker.py) seeing a platform user ID and a Noise socket proving possession of a key do not establish that they belong together. Do not enable automatic sharing on that basis. A manual VRChat invitation cannot waive the check. Discord instead needs current, explicit full-call confirmation; changes invisible to Puri remain the user's responsibility.
- **Network and runtime:** compare topic discovery and keyed attempts on the same two hosts, repeating only on networks where the result would change the choice (e.g. asymmetric NAT, blocked UDP or regional reachability). Start with an eligible two-person room. Record candidate seen, authenticated session, activation, failure reason and recovery separately. Disable the metadata service after connecting; also try a self-contained invitation with no lookup. Test the packaged helper's lifetime across sleep, shutdown and recovery. Measure idle traffic, CPU/RSS and active traffic on those clients. Neither a working registry nor an invitation makes a blocked peer socket work.
- **Useful delivery:** follow the same committed source unit from sender through the actual receiver Peer request owner, first readable destination update, final publication and new context. Exercise one utterance spanning each direction of a route change, a delayed old result and then fresh speech. Inspect both sinks and request/context admission; a clean overlay alone cannot rule out duplicate work. Receiver provider choice and Peer output policy stay intact; Peer speech is not Self and never goes to the chatbox. A read on a socket does not prove overlay presentation.
- **Heard voice:** on the receiver, record the rendered caption and platform audio on a common calibrated timeline for the *same unit*. Compare the platform playout of that unit against source-end → Self commit → P2P receipt → readable translation. Record start versus end of audible speech explicitly. Do not subtract unsynchronized device clocks, halve an RTT to invent a one-way delay, or compare a completed caption with the start of a different word. Earlier arrival than the legacy Peer caption does not mean earlier than the heard audio.
- **Privacy and spend:** before operating any registry, check the serialized HTTP request, response, cache behavior, errors and Worker/DO logging in a controlled environment. Allow only scoped opaque room/session metadata, expiring listener keys and discovery fields. Do not accept audio, original or translated text, derived speech metadata or encrypted speech content. Disable payload logging and caching; do not use the Worker as an optional content relay. Existing user-selected MT providers are a separate boundary.

Prompt/context policy stays with [#485](https://github.com/kapitalismho/PuriPuly-heart/issues/485), chatbot integration with [#484](https://github.com/kapitalismho/PuriPuly-heart/issues/484); UI remains undecided. No human-speaker recognition, platform mute/distance reproduction, or proximity subgroup is inferred.
