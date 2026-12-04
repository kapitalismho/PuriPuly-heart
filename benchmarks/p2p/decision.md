# #497 — should Peer captions use a speaker's finalized Self original?

Investigation for [#496](https://github.com/kapitalismho/PuriPuly-heart/issues/496); decision input for [#498](https://github.com/kapitalismho/PuriPuly-heart/issues/498). No change to the app, provider settings, or deployed services.

For a fresh assessment, start with the [English evidence handoff](handoff.md). It separates original-text measurements, caption observations, real-world unknowns, and the historical recommendations recorded here.

**Decision (owner, 2026-12-04): PROCEED with #498.** The earlier DEFER is lifted; see [item 12](#owner-decisions-2026-12-04) for why and for the first step. Items 1–11 below are the design for #498.

**Earlier decision (2026-11-23): DEFER production #498; keep existing Peer recognition and translation.** Direct originals can advance a completed caption in an established session, but in the cutover-heavy replay they produced fewer readable captions overall. A private DHT carried data; it did not solve eligibility, coverage during transitions, or internet reachability. For the next feasibility check, start with topic discovery and a self-contained keyed invitation, not a deployed registry. Keep original-only delivery and immediate receiver MT; do not adopt a wait, race, prompt change or new translation service.

**Update, 2026-11-27:** DEFER was kept, and #498 was not authorized. Two of its reasons now have newer evidence:
- A same-PC VRChat capture measured a median voice-leg delay of 407 ms, and Peer recognition was less accurate than the speaker's own capture in every measured cell. See the [route panel](route_panel.md).
- Most of the replay's direct losses came from the receiver's transition rule, not from the transport. See the [transition follow-up](#when-does-sharing-improve-useful-captions).

The owner's design choices for a future implementation are listed under [owner design decisions](#owner-design-decisions-2026-11-27), [2026-12-01](#owner-decisions-2026-12-01) and [2026-12-02](#owner-decisions-2026-12-02). Open checks are under [remaining work](#remaining-work-2026-12-01). Internet reachability remains unmeasured; it is #498's first step.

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
3. **Rewind on fallback.** *Replaced on 2026-12-01 by [item 9](#owner-decisions-2026-12-01), which resumes from the last original instead of matching segments.* While direct, the receiver keeps the latest **7 s** of VRChat audio in memory and runs no recognition on it. On fallback, it:
   - runs VAD over that buffer;
   - matches each speech segment, by time, to the originals it already received;
   - runs Peer recognition only on unmatched segments.

   A segment is not shown when its match is ambiguous, for example when it overlaps another direct speaker's received original. This covers two cases: originals lost in a dying connection, and direct-captured units that span the cutoff, which the sender never dispatches.

   A whole segment is recoverable only if its length plus about 1.35 s fits in the buffer. The 1.35 s is hangover, recognition and detection, minus the voice delay. In the route panel's natural windows with decay, that held for:
   - English: 29/31 segments, 81% of speech;
   - Japanese: 10/19 segments, 32% of speech.

   A segment that begins before the buffer is not shown.
4. **Participant relay for unreachable pairs.** *On hold since 2026-12-01; see [item 7](#owner-decisions-2026-12-01).* When two participants cannot connect directly, for example because both are behind randomizing NATs, another participant in the same 3–4 person group relays their end-to-end encrypted stream as a blind relay. Our Workers still never carry content (#496). This does not help a two-person room, a group whose members all have randomizing NATs, or a participant whose UDP is blocked.

Only item 1 has been replayed. Item 3 is untested. The [network lab](netlab.md) (2026-11-30) ran items 2 and 4 against real Hyperswarm across simulated NATs:
- **Item 2:** detection took 0.7–1.0 s. Wi-Fi presets caused no false trigger; mobile presets triggered on real multi-second stalls.
- **Item 4:** HyperDHT's built-in `relayThrough` works only through an open/public participant. The relay should instead forward over existing connections. A randomized participant may take minutes to reach the others, or may not reach them at all, which limits when a relay exists.

## Owner decisions, 2026-12-01

These extend the decisions above with the same status: design inputs for a future #498, not approval to implement.

5. **Delivery guards.** Add only guards that cost no caption delay and no new subsystem.
   - **Heartbeat on the originals' path.** The sender's app emits the heartbeat where it dispatches originals, on the same stream. The receiver's app checks it where it admits originals. The network helper never generates heartbeats on its own, and heartbeats never use a separate channel. The stream is reliable and ordered, so a received heartbeat means every original sent before it has arrived. This catches a stalled link between the app and its helper, and a connection open on one side only, which the network lab observed.
   - **Generation in the heartbeat.** Each heartbeat carries the generation the sender tags its originals with. The receiver switches to direct only when it matches the receiver's current generation. Without this, a live connection could deliver originals that are all rejected as stale, for example after a reconnect. Activation may wait up to one heartbeat (0.5 s) longer while Peer still serves; caption delay does not change.
   - **Protocol version in discovery.** Derive the topic and invitation key from the protocol version. Clients with incompatible versions never connect, and their receivers stay on Peer.
   - **Sender-side states use existing readiness.** Sharing off and a failed Self pipeline are sender readiness failures under #496. The mute state follows normal use; see [remaining work](#remaining-work-2026-12-01). The sender reports each change once over the connection. No separate guard is needed:
     - the sender knows these states;
     - the same failures already break that sender's own chatbox translation;
     - the outcome is Peer, as today.

   Already covered without new guards:
   - **A pair that never connects or connects late:** each receiver starts on Peer and switches only when originals arrive from every other member.
   - **A stall followed by a burst:** fallback changes the generation, so late originals are rejected and recovery (item 9) covers the window.
   - **Retries and duplicates:** utterance identity.

   Not adopted:
   - **Readiness flags or sequence numbers in every heartbeat:** the reliable ordered stream makes them redundant.
   - **A limit on repeated fallback and resume:** wired and Wi-Fi presets caused no false trigger, and the existing stabilization rule applies. A limit would only delay resume.
   - **Detecting missing originals from game audio:** world music and video fool it, and it cannot tell speakers apart.

6. **Each receiver switches on its own.** This restates #496 and the [activation replay](activation.py).
   - A receiver uses direct originals only when they arrive from every other member. It then runs no Peer recognition.
   - Otherwise it uses Peer for everyone and ignores received originals. Peer recognizes the whole game mix, so it cannot leave out one speaker.
   - Receivers in one instance may differ. If only A–B cannot connect in a four-person room, A and B use Peer while C and D use direct.
   - Sending does not depend on the sender's own receive route.

7. **Participant relay on hold.** Item 4 is not built for now.
   - **Built-in relay:** HyperDHT's built-in relay works only through an open/public participant. It always opens a new connection to the relay instead of reusing the existing one (`c.dht.connect(publicKey)` in `hyperdht/lib/connect.js`, unchanged in 6.37.0). Through a typical home router, a randomized peer could not complete that new connection in time.
   - **Forwarding:** forwarding over existing connections worked in the lab, but it is our own protocol. It needs sender authentication, deduplication, relayed heartbeats and a choice of relay.
   - **Expected gain is small.** The target users are PC VRChat players on home broadband, either wired or on Wi-Fi from a home router; mobile networks are excluded. Pairs that cannot connect directly should be uncommon there, although no current measurement exists. An unreachable pair keeps only those two receivers on Peer (item 6).
   - **When to reconsider:** if real use shows recurring unreachable pairs. First try making HyperDHT's relay reuse the existing connection to the relay participant, which would keep the relay below the app.

8. **Own chatbox stays on.** Each sender keeps sending its own chatbox even when everyone in the instance is on P2P. This closes the question left open on 2026-11-25.

9. **Recovery on fallback: resume from the last original.** This replaces the segment matching of item 3; see the [replay](#remaining-work-2026-12-01).
   - **While direct:** the receiver keeps the latest 7 s of VRChat audio in memory and runs no recognition on it.
   - **On fallback, it finds the cut point:** where the last original received from any sender ended, on the receiver's own audio clock. The sender includes the time from speech end to dispatch with each original. The receiver subtracts that from the receipt time and adds an estimate of the voice delay D (about 0.4 s).
   - **Then it hands the audio to Peer:** the buffered audio from the cut point, then live audio. If the cut point is older than the buffer, it starts at the buffer start; speech already in progress there is not shown.
   - **Nothing else is needed:** no per-segment matching and no ambiguity rule.
   - **Replay results:** it recovered 71–95% of the speech a fallback would lose, against 37–79% for item 3. It re-recognized delivered speech in no event. D estimates from 200 to 500 ms gave nearly the same result.
   - **Buffer length:** 7 s is a starting value. Long Japanese units needed up to about 9 s at p90.

## Owner decisions, 2026-12-02

Same status: design inputs for a future #498, not approval to implement.

10. **Identity binding: prevent mistakes, with a roster key.**
    - **Threat level:** stop mistakes, plus outsiders who do not know everyone in the instance. Not stopped: a modified Puri run by someone who knows the whole roster. VRChat account authentication is not used.
    - **The roster key:** the sorted `usr_` IDs of everyone in the instance, including the local user, as read from this PC's VRChat log. People inside the instance read it from their own logs. An outsider must know who exactly is present at that moment, including strangers.
    - **Own ID:** match the `Initialized PlayerAPI "…" is local` name to that instance's `OnPlayerJoined` line. If that does not give exactly one ID, do not use P2P.
    - **Eligible instances:** Friends+, Friends, Invite+ and Invite, read from the `Joining wrld_…` line. The current parser discards that line's instance ID.
    - **Topic:** derived from the protocol version, the full instance ID and the roster key. It changes whenever someone joins or leaves. Open connections stay; the client announces on the new topic.
    - **Hello:** each side sends its own `usr_` ID, the instance ID, its run ID and a proof that it knows the current roster: a MAC keyed by the roster key over that connection's handshake. When the roster changes, the proof is sent again over the open connection.
    - **Sending:** originals go only to peers whose proof matches the current roster and whose ID is in it and claimed by exactly one key.
    - **Activation:** unchanged. The roster minus the local user must equal the IDs claimed by verified, live, ready peers whose generation matches.
    - **Anything unknown:** Peer.
    - **Why:** the instance ID is not secret: world, a 5-digit number, owner and region, with no nonce. With a topic derived from it alone, anyone who knows it could learn every Puri user's public IP there without appearing in the roster. With a modified Puri, they could also claim a member who has no Puri, then read the room's originals and hide that member from receivers. See [network lab §5](netlab.md#5-an-outsider-who-knows-the-topic).
    - **Cost, from [network lab §6](netlab.md#6-topic-from-the-roster-cost-of-changing-it):**
      - Open connections survived every topic change.
      - Each change cost about 3 KB of DHT traffic per client.
      - No Puri server is involved.
      - After a join, the newcomer cannot connect during its world load (8–26 s in this PC's logs), so P2P activates later by one public-DHT discovery plus connection. Peer serves meanwhile. Public-DHT discovery time is unmeasured.
    - **Rejected:**
      - Proving presence by voice timing: proofs can be relayed, and music breaks it.
      - A user notice instead of a fix.
      - A manual room code: it gives up automatic activation.
      - Restricting P2P to Invite instances: partial protection only.
11. **No registry on our Workers; discovery uses the public-DHT roster topic only.** This replaces #496's starting design of short HTTP register-and-list. The 2026-11-24 recommendation had already deferred that design.
    - **Measured on 2026-12-02** over the real internet ([network lab §7](netlab.md#7-public-dht-against-a-registry-on-our-workers-real-internet)): two clients learning a new roster exchanged messages after 2.7 s by public-DHT topic, against 0.9 s by a temporary metadata-only Workers registry (medians, 10 trials each).
    - **Why not:**
      - The registry would only start P2P about 1.7 s sooner after each join, and Peer serves either way.
      - It would not change connection success, caption delay or startup.
      - In exchange, our Workers would see room hashes, keys and client IPs.
      - It would cost one Worker and one Durable Object request per client per roster change.
      - It would need a second discovery path, because P2P must keep working during a Worker outage.
    - **Reconsider if** real use shows public-DHT discovery taking much longer, for example in other regions or networks.
    - Our Workers carry nothing for P2P. This includes no content, as before (#496).

## Owner decisions, 2026-12-04

12. **Proceed with #498.** The 2026-11-23 DEFER is lifted. Its reasons have been answered or turned into design decisions:

    | Reason for DEFER | Now |
    |---|---|
    | Fewer readable captions in the replay | Mostly the receiver's transition rule, not the transport ([transition follow-up](#when-does-sharing-improve-useful-captions)). Replaced by `drain` (item 1) and recovery from the last original (item 9). |
    | No speed or accuracy case | Through VRChat on one PC, direct was about 0.4 s earlier, and Peer recognition was less accurate in all 10 measured cells ([route panel](route_panel.md)). |
    | Eligibility and identity unsolved | Roster key (item 10), [confirmed with two accounts](#two-accounts-in-one-instance-result). |
    | Discovery unsettled | Public-DHT roster topic, no registry (item 11). |
    | Internet reachability unmeasured | Still unmeasured. It needs the helper packaged in the app, so it becomes #498's first step. |

    - **First step of #498:** the packaged client and its real-network check ([remaining work](#remaining-work-2026-12-01)). If it often fails to connect on real home networks, stop and report to the owner before building the rest.
    - **Why the risk is small:** whenever P2P is not connected, eligible and ready, each receiver stays on Peer, as today.
    - **Translation:** original-only delivery with immediate receiver MT. No wait, race, prompt change or new translation service.

## Remaining work, 2026-12-01

**Light checks**

**1. Mute state at startup: dropped (owner).** P2P uses the existing [mute gate](../../src/puripuly_heart/core/audio/gate.py) as in normal use. While VRChat has not reported the mute state, P2P behaves as normal Self use does: the gate passes audio after 1 s. Keeping VRChat's mute state in sync is the user's job. This replaces the 2026-11-25 rule that nothing is sent while the state is unknown.

**2. Joins for senders using local recognition: keep the Peer join rule unchanged (owner).** It behaves differently on local text, but neither difference is a regression.

[`join_check.py`](join_check.py) did the following:
- It kept one speaker from each source recording and silenced the rest:
  - AMI ES2004d, FEE013, 37 min;
  - IngCrowd dialogue 04, speaker_1, 12.7 min.
- It cut that speech with Self VAD plus decay and recognized each piece.
- It ran the receiver's `join_action` on consecutive pieces, with a Korean target.
- Each boundary is labeled from the human transcript: a sentence-final mark there means "sentence end"; otherwise "mid-sentence".

| Recognizer | Pieces ending in `.` `?` `!` `。` | Mid-sentence pauses ≤ 1.5 s joined | Sentence-end pauses ≤ 1.5 s joined | Decay boundaries joined, mid / end |
|---|---:|---:|---:|---:|
| en, human transcript | 121/221 | 32/34 | 9/21 | 23/29, 6/17 |
| en, Gemini Transcribe | 85/166 | 18/22 | 5/12 | 15/25, 1/11 |
| en, Granite (local) | 223/225 | **6/35** | 3/23 | 21/30, 5/17 |
| ja, Gemini Transcribe | 90/149 | 18/22 | 3/25 | 17/28, 3/25 |
| ja, Granite (local) | 25/160 | 22/23 | **22/28** | 30/30, 17/29 |
| ja, Parakeet (local) | 0/163 | 24/24 | **27/31** | 30/30, 15/29 |

- **Why:** the text-shape test (R0) reads each piece's final punctuation. Local recognizers decode each piece on its own, so that mark carries no sentence information.
  - Granite ends almost every English piece with a period, so mid-sentence pieces stay apart. Example: "…use a kinetic charger." / "Standard chip."
  - The Japanese local recognizers almost never end with `。`, so pieces join even after a finished sentence.
- **Decay boundaries work:** R1 joins them from the seal reason, not the text.
- **Why no change:** the baseline is today's local Peer, which never joins (#278 turned local joins off).
  - English local senders join natural pauses about as rarely as today. They now also rejoin decay cuts.
  - Japanese local senders over-join. That puts two sentences in one caption and translates the earlier one again. The request count stays the same; tokens and visible caption changes go up. This is update burden, the last item in #278's order, not a split.
- **Rejected option:** ignoring a trailing `.` or `。` for local senders. English Granite then joined 29/32 mid-sentence pauses, but also 19/21 sentence-end pauses. It would add a recognizer-specific rule and spread over-joining to English.
- **Revisit** if Japanese users find over-joined captions a problem. The sample was one speaker per language.
- **Other notes:**
  - Pauses over 1.5 s never join, for any recognizer.
  - Gemini returned no text for 59 English pieces, mostly fillers such as "um" and "Mm-hmm".
  - One Japanese Gemini request failed with a quota error.

**3. Recovery on fallback (item 3): needed, and a simpler form works better.**

[`rewind_check.py`](rewind_check.py) replays the [route panel's](route_panel.md) two natural windows. Each window has the speaker's capture and the listener's VRChat capture on one clock.
- **Fallback times:** a fallback is assumed every 100 ms from 11 to 121 s.
- **Two kinds of event:**
  - A lost connection to one sender, detected 1 s later.
  - A planned change such as a roster change. Units spanning it are not dispatched.
- **Senders:** "per speaker" treats each annotated speaker as a separate sender; "one sender" treats the whole window as one.
- **Assumed values:** decode 300 ms, text transit 40 ms, and a receiver estimate of D = 400 ms. The measured D was 404–407 ms.

Two recovery methods are compared:
- **Item 3 as designed:** VAD over a 7 s buffer, then time-matching each segment to the received originals.
- **Resume from the last original:** on fallback, feed Peer the buffered audio from the estimated end of the last original received from anyone, then continue live.

| Window, senders, event | Events losing speech | Speech lost per event | Item 3 as designed | Resume from the last original |
|---|---:|---:|---:|---:|
| en, one, connection loss | 91% | 4.0 s | 77% | 92% |
| en, one, planned | 78% | 3.3 s | 79% | 95% |
| en, per speaker, connection loss | 81% | 3.3 s | 60% | 78% |
| en, per speaker, planned | 75% | 3.0 s | 57% | 77% |
| ja, one, connection loss | 100% | 8.2 s | 51% | 74% |
| ja, one, planned | 95% | 7.2 s | 55% | 80% |
| ja, per speaker, connection loss | 98% | 5.1 s | 38% | 72% |
| ja, per speaker, planned | 96% | 4.6 s | 37% | 71% |

The last two columns are the share of lost speech each method recovered.

- **Without recovery,** a fallback during conversation drops about one unit: the one being spoken. These windows are dense (speech 70% of the en window, 92% of ja), so real rooms lose less per event.
- **Item 3 as designed** lost speech in two ways:
  - to ambiguous matches when there were several speakers;
  - to Japanese segments that began before the 7 s buffer.

  It also re-recognized already delivered speech in up to 7% of events.
- **Resume from the last original** needs no per-segment matching, recovered more, and re-recognized delivered speech in no event.
  - Setting the D estimate anywhere from 200 to 500 ms changed recovery by at most 4 points; 600 ms lost 6.
  - The buffer needed to reach the last original's end was 1.8–4.7 s at p50 and 4.3–9.3 s at p90.
- **When fallbacks happen:** at every switch from direct to Peer. That includes:
  - a lost connection;
  - any change in who is in the instance, under the current generation rule;
  - a sender's sharing or Self failure.
- **No usable frequency data:**
  - This PC keeps one day of VRChat logs, and they are mostly test sessions.
  - A US broadband study reports average availability of at most 99% in hourly samples (17.8 h of downtime a year), not counts of short interruptions ([Bischof et al.](https://arxiv.org/abs/1709.09349)).
- **Owner decision (2026-12-01):** keep recovery and resume from the last original ([item 9](#owner-decisions-2026-12-01)).

Reproduce from the repository root with the project Python. Use the ASR data and model locations from the [route panel](route_panel.md#reproduce).

```sh
python -B benchmarks/p2p/join_check.py prepare --output $OUT --sources $DATA/sources
# benchmarks/asr/run.py --mode primary for granite/en, granite/ja, sherpa-ja/ja with --inputs $OUT/asr-inputs --data-root $OUT/asr-data --output $OUT/asr-results
# benchmarks/p2p/route_panel_gemini.py $OUT --language en|ja --env-file <env file with GEMINI_API_KEY>
python -B benchmarks/p2p/join_check.py analyse --output $OUT
python -B benchmarks/p2p/rewind_check.py <route panel natural capture directory> --output rewind.json
```

**Before and during #498.** Details are under [what would change the decision](#what-would-change-the-decision).
- **Identity binding: decided as [item 10](#owner-decisions-2026-12-02), prevent mistakes with a roster key.** Still to check:
  - **Log facts, from this PC's three VRChat logs (13 instance entries):**
    - The local ID can be found: the "is local" name matched exactly one join line in all 13 entries. A login line, `post login checks for … (usr_…)`, also carries it.
    - Instance IDs have no nonce.
    - Other players' chatbox text is not logged.
  - **Two accounts in one instance: checked on 2026-12-04** ([result](#two-accounts-in-one-instance-result)). Both logs gave the same instance ID, roster and own ID in all four access types, so the roster key stands. After a join, the existing member's log lags by about 0.8 s. After a client is killed, the survivor's log keeps it for about 20 s.
  - **Discovery speed:** measured on 2026-12-02; the owner decided against a registry ([item 11](#owner-decisions-2026-12-02)).
  - **Earlier wording:** before the roster key, the recommendation said impersonation needs a modified Puri inside the same instance and harms only captions. [Network lab §5](netlab.md#5-an-outsider-who-knows-the-topic) showed that this was wrong for an instance-ID topic.
- **Packaged client.** Ship the Hyperswarm helper in the app. Check start, shutdown, sleep, resume and Windows firewall behavior. Check public-DHT connectivity on actual networks with this client, instead of a separate phone-hotspot test: with mobile networks excluded, a hotspot's carrier NAT does not represent the users.
- **Running app.** Across a route change, one utterance enters translation, captions and context exactly once.

**Next steps, in order:**
1. Packaged client.
2. Running-app checks.

Both are the first part of #498 ([item 12](#owner-decisions-2026-12-04)).

### Two accounts in one instance: result

**Question.** The roster key ([item 10](#owner-decisions-2026-12-02)) works only if every Puri in an instance reads the same instance ID and the same roster from its own VRChat log, soon after each join or leave. Before this check, only one account's logs had been read.

**Result (2026-12-04).** Questions 1, 2 and 4 hold, so the roster key stands as designed. Rows: [`roster_check_results.jsonl`](roster_check_results.jsonl), one per visit both accounts shared, plus a summary row. Watcher and analysis: [`roster_check.py`](roster_check.py).

| # | Question | Result |
|---|---|---|
| 1 | Same `Joining wrld_…` string in both logs? | Yes, in all 6 shared visits to 4 instances: Friends+ (2 visits), Friends (2), Invite (1), Invite+ (1). The Invite and Invite+ IDs carried no `nonce` or other per-account field. |
| 2 | Same `usr_` set once quiet? | Yes, A and B in both logs on all 6 visits. Checked after the roster had been unchanged for 18–2882 s. |
| 3 | How long until the other log agrees? | **Join:** the newcomer's log listed itself and the member in one read. The member's `OnPlayerJoined` followed 759–809 ms later (6 joins, median 765 ms). Before that, the newcomer loaded the world for 7.7–13.0 s after its `Joining` line. **Leave:** for Home or a move to another instance, the remaining member's `OnPlayerLeft` came 558–563 ms *before* the leaver's own `OnLeftRoom` (5 leaves). It came 1.2–1.3 s after the Home click (2 of those). |
| 4 | Does "is local" give exactly one own ID? | Yes: it matched exactly one `OnPlayerJoined` line in all 13 entries (A 4, B 9). Each match equals the account's `post login checks for … (usr_…)` ID. |
| 5 | Kill → survivor's `OnPlayerLeft`? | 20.4 s (1 kill). |

The app's [`parse_vrchat_scene_line`](../../src/puripuly_heart/core/vrchat_scene_parser.py) gave the expected event for all 97 scene lines the watcher recorded, and the same user ID on all 47 join and leave lines. No ID-less join or leave lines appeared.

**What this means for the design:**
- **Join:** the two rosters disagree for about 0.8 s after the newcomer's batch. A roster change should be treated as unconfirmed for at least about 1 s before activation.
  - This is short next to the newcomer's world load (8–13 s), which is the main delay. [Network lab §6](netlab.md#6-topic-from-the-roster-cost-of-changing-it) already counts that delay.
- **Graceful leave:** both logs change within about 1.3 s of the click, the remaining member's first.
- **Crash or kill:** for about 20 s the survivor's roster still lists a member whose Puri is gone. Activation then fails on the missing member, which is safe, and the instance stays on Peer until the leave appears.

**How it was run.** One PC, two desktop clients (`--profile=0` main account A, `--profile=1` second account B) on one network; the owner signed in and moved the clients.
- `roster_check.py watch` tailed both new logs on one monotonic clock (50 ms polling). It mapped each log to its profile from the process start order, and replaced IDs and names with per-run salted hashes. Raw logs and the event file stay on the PC.
- Steps:
  1. B joined A's Friends+ instance, went Home, and rejoined.
  2. A moved to a new Friends instance, and B followed, went Home and rejoined.
  3. A moved to an Invite instance, then an Invite+ instance; B followed each by invitation.
  4. `roster_check.py kill-b` terminated B.
- Because timing matched across Friends+ and Friends, Home-and-rejoin was skipped for Invite and Invite+ (owner and Claude, 2026-12-04). A moving with B following stands in for a group move.
- The optional block check was not run.
- To reproduce: start `python -B benchmarks/p2p/roster_check.py watch` before the clients; use `status` after each step and `analyse --write` at the end.

**Limits.** Two accounts on one PC and one network, no third player, and no account without Puri. Timings are from 6 joins, 5 graceful leaves and 1 kill; they varied by about 50 ms, so more repetitions are unlikely to change the design. A real room may have players whose logs behave differently, for example on Quest. Only PC users run Puri, but their logs still list Quest players.

<details>
<summary>Plan as written before the run (2026-12-02)</summary>

**What to find out:**

| # | Question | Why it matters | If it fails |
|---|---|---|---|
| 1 | Is the `Joining wrld_…` string identical in both logs? Check it for Friends+ (`hidden`), Friends (`friends`), Invite+ (`private` with `canRequestInvite`) and Invite (`private`). | The topic and the roster key include the instance ID. | Find the differing field. Derive the ID from the fields that match (world, instance number, access type, owner), then check again. |
| 2 | Once the instance is quiet, does each log give the same set of `usr_` IDs? Count `OnPlayerJoined` minus `OnPlayerLeft` since the last `Joining` line, including the local user. | A mismatch keeps P2P off for that instance. | Find the cause. If it is a common case, redesign; if rare, that instance stays on Peer. |
| 3 | How long after one log changes does the other log agree? Measure the newcomer's own roster batch against the existing member's `OnPlayerJoined` line, and a leave against the remaining member's `OnPlayerLeft`. | This is how long a roster change stays unconfirmed, which delays activation. | No threshold. Record it as an input to the stabilization rule. |
| 4 | Does the "is local" name match exactly one `OnPlayerJoined` line in every instance entry, for both accounts? | Each Puri must know its own ID. | Use the login line `post login checks for … (usr_…)` instead, after checking it on both accounts. |
| 5 | After a client is killed, how long until the other log shows `OnPlayerLeft`? | Until then, the survivor's roster includes a member with no running Puri. P2P stays off, which is safe, but this is how long. | Record only. |

**Setup.**
- **Clients:** one PC, two desktop VRChat clients started with different `--profile` values. Both write to `%LOCALAPPDATA%Low\VRChat\VRChat`, in separate `output_log_*.txt` files.
- **Accounts:** two accounts that are friends with each other.
- **Sign-in:** the owner signs in to both clients. Claude never sees or types the credentials.
- **Watcher:** a small script, written when the task starts, tails both newest logs.
  - It stamps each relevant line with one monotonic clock as it arrives, which is finer than the logs' 1 s timestamps.
  - It parses with the app's [`parse_vrchat_scene_line`](../../src/puripuly_heart/core/vrchat_scene_parser.py), plus the `Joining` and "is local" lines.
  - It replaces `usr_` IDs with per-run salted hashes and drops display names. Only that output is kept. Raw logs stay on the PC.
- **Logging check:** before starting, confirm that both clients write the `[Behaviour]` lines the parser needs, which are at Debug level.

**Steps.** The owner moves the clients; Claude runs the watcher and reads the results. About 20 minutes.

1. A creates a Friends+ instance in a light world. B joins through A. Wait 30 s.
2. B goes home, then rejoins A's instance. Wait 30 s each time.
3. Repeat steps 1–2 with a Friends instance, an Invite+ instance (A invites B) and an Invite instance.
4. A moves to a new instance and B follows, to see a group move.
5. With both in one instance, kill B's process from Task Manager. Watch A's log until `OnPlayerLeft`, up to 2 minutes.
6. Optional: A blocks B, B rejoins, then A unblocks. This shows whether a block hides B from A's roster.

**Result.**
- Record one row per step: question 1–5 results and timings, with A and B as labels.
- Put the rows and the watcher under `benchmarks/p2p/`, and link them here. Raw logs are not committed.
- If questions 1, 2 and 4 hold, the roster key stands as designed. Question 3 sets how long activation waits after a roster change. Any failure goes back to the owner with the cause.
- **Limits:** two accounts on one PC and one network, no third player, and no account without Puri. A real room may have players whose logs behave differently, for example on Quest. Only PC users run Puri, but their logs still list Quest players.

</details>

## What would change the decision?

- **Identity and eligibility:** exercise exact instance transitions, late startup, incomplete/stale roster and the full participant set in the running app. The current [snapshot](../../src/puripuly_heart/core/vrchat_scene.py) exposes status/count, not authenticated member-to-key bindings. The [tracker](../../src/puripuly_heart/core/vrchat_scene_tracker.py) seeing a platform user ID and a Noise socket proving possession of a key do not establish that they belong together. On 2026-12-02 the owner accepted self-reported IDs bound by a roster key, at the "prevent mistakes" level ([item 10](#owner-decisions-2026-12-02)). Do not enable automatic sharing on a weaker basis. A manual VRChat invitation cannot waive the check. Discord instead needs current, explicit full-call confirmation; changes invisible to Puri remain the user's responsibility.
- **Network and runtime:** compare topic discovery and keyed attempts on the same two hosts, repeating only on networks where the result would change the choice (e.g. asymmetric NAT, blocked UDP or regional reachability). Start with an eligible two-person room. Record candidate seen, authenticated session, activation, failure reason and recovery separately. Disable the metadata service after connecting; also try a self-contained invitation with no lookup. Test the packaged helper's lifetime across sleep, shutdown and recovery. Measure idle traffic, CPU/RSS and active traffic on those clients. Neither a working registry nor an invitation makes a blocked peer socket work.
- **Useful delivery:** follow the same committed source unit from sender through the actual receiver Peer request owner, first readable destination update, final publication and new context. Exercise one utterance spanning each direction of a route change, a delayed old result and then fresh speech. Inspect both sinks and request/context admission; a clean overlay alone cannot rule out duplicate work. Receiver provider choice and Peer output policy stay intact; Peer speech is not Self and never goes to the chatbox. A read on a socket does not prove overlay presentation.
- **Heard voice:** on the receiver, record the rendered caption and platform audio on a common calibrated timeline for the *same unit*. Compare the platform playout of that unit against source-end → Self commit → P2P receipt → readable translation. Record start versus end of audible speech explicitly. Do not subtract unsynchronized device clocks, halve an RTT to invent a one-way delay, or compare a completed caption with the start of a different word. Earlier arrival than the legacy Peer caption does not mean earlier than the heard audio.
- **Privacy and spend:** before operating any registry, check the serialized HTTP request, response, cache behavior, errors and Worker/DO logging in a controlled environment. Allow only scoped opaque room/session metadata, expiring listener keys and discovery fields. Do not accept audio, original or translated text, derived speech metadata or encrypted speech content. Disable payload logging and caching; do not use the Worker as an optional content relay. Existing user-selected MT providers are a separate boundary.

Prompt/context policy stays with [#485](https://github.com/kapitalismho/PuriPuly-heart/issues/485), chatbot integration with [#484](https://github.com/kapitalismho/PuriPuly-heart/issues/484); UI remains undecided. No human-speaker recognition, platform mute/distance reproduction, or proximity subgroup is inferred.
