# #498 option C: historical idle-retirement baseline

For the later next-utterance implementation, see the [live handoff result](live_gemini_498_handoff_result.md). The timings below describe the earlier implementation only.

One owner-approved Windows run reached **the real Gemini Transcribe service**. All five nonempty native events reached ordinary Self and its translated OSC output. The controlled listener received the two events before the cutoff and the two from the fresh session, with the exact native IDs and text. It did not receive the event from the old session after the cutoff. **Cutoff to fresh sender readiness was 65.191 s** in this run; this is not a recovery-time guarantee.

## What ran

- Integrated working files on branch `issue-498`, based on `28495678138e`, locked Python 3.14 selected by `uv python find 3.14`, checkout `src` first. Product Git blob prefixes at launch: `providers/stt/gemini_transcribe.py` `4ac9f9646088`; `core/runtime/self_capture.py` `b081c1f9b7ae`; `core/stt/scoped_engine.py` `fa5965c7fa5b`; `core/peer_sharing/sender.py` `bdbec0a41a5b`; `core/peer_sharing/session.py` `3f9a791da0e9`; `core/orchestrator/self_translation_channel.py` `6e1d7cdcb4c5`; `app/services/peer_sharing.py` `81166dc8fde3`. These identify the tested working files, not a merged revision.
- The five short English clips were synthesized offline for this run with Windows `System.Speech`. The 16 kHz mono source fed timestamped 512-sample frames and silence into ordinary Self capture, its bundled Silero VAD, the scoped engine and normal Gemini adapter. No microphone, private audio, actual VRChat log, DHT or Worker. The five padded source clips totaled 15.456 s; including silence, 2,183,424 PCM bytes reached the SDK send boundary. No replay or second recognition pass.
- Explicit Gemini Transcribe, `gemini-3.5-transcribe-live`, both connections. Only the app's configured canonical Gemini credential lookup and its supported environment fallback were available to STT; no model change, Rolling fallback, billing probe, credential migration or settings write. This is the app's designated free-tier credential route; the provider did not report the account billing tier. Real provider traffic was restricted to Gemini; translation used an owned loopback HTTP endpoint returning `Read: <source>`, not another external model.
- Two production sharing-session owners exchanged serialized frames and heartbeats on an in-process ordered link. A synthetic two-member room observation and an explicitly ready listener replaced VRChat and remote capture. **Listener receipt** means its session accepted a wire original and handed it to the controlled receiver. It is not listener MT/display or real-network evidence. The ordinary Self path continued through app MT, paginator, a decoded loopback `/chatbox/input` packet, and the production desktop Self caption window with the staged local Flet client.

## Observed order

Labels below are local aliases, not real IDs. Within each provider epoch receipt sequence is native to that epoch. The seal interval measures the event **after the latest observed written audio fence**; neither this interval nor the input order identifies a provider fragment's audio segment.

| Native unit | Epoch:receipt | After last fence | Ordinary Self + translated OSC | Listener |
|---|---|---:|---|---|
| U1 | 1:1 | 295 ms | Both | Exact original, generation 8 |
| U2 | 1:2 | 285 ms | Both | Exact original, generation 8 |
| U3 | 1:3 | 435 ms | Both | None: old provider session was revoked |
| U4 | 2:1 | 269 ms | Both | Exact original, generation 14 |
| U5 | 2:2 | 247 ms | Both | Exact original, generation 14 |

No SDK `finished` flag was present on any receipt. None was observed before a local VAD seal; none of the five source-input windows produced a second nonempty event. This small sample is not a fragmentation rate, proof of per-piece attribution or a live test of duplicate text. The four wire originals had unknown acoustic gap and seal, and explicitly estimated end delays of 1,039 / 986 / 1,021 / 995 ms respectively.

For U2 the listener admitted the unprefixed sailboat sentence; Self emitted `Read: …` on OSC and the [owned Self window](live_gemini_498_live_pre.png) rendered the source and controlled translation. The observation changed to the second room during an open Self turn. Sender readiness and listener direct mode both dropped in the cutoff's logged millisecond. **3.760 s later** U3 arrived on the revoked provider session: `Purple lanterns light the quiet garden.` The ordinary Self owner admitted its native ID; its translated OSC packet arrived at +3.763 s. The [owned Self window](live_gemini_498_live_cutoff.png) displayed both lines. Neither a sender publication nor a listener original was recorded for U3. This establishes preservation of this late result, not identical behavior in every merge case.

| From observed room cutoff | Observation |
|---:|---|
| +63.771 s | Old engine retired for `provider_idle_timeout`, 60.011 s after the last native event. No forced rotation. |
| +64.596 s | Began feeding new synthetic speech after waiting for natural retirement. |
| +64.797 s | Fresh VAD onset and new provider connect attempt. |
| +65.191 s | Fresh connection opened; sender reported ready on clean mapped audio. Connect start to ready: 394 ms. |
| +65.328 s | Listener returned to direct. No original arrived while it was on fallback. |
| +68.565 s | Listener admitted U4, the first original from epoch 2. |

[Sanitized event record](live_gemini_498_observed.json). Times use the sender process's monotonic clock, not synchronized clocks on different machines. Text labels compare the unmodified strings in memory; the first transcription was outside the synthetic phrase vocabulary and its content is omitted. Raw native IDs, participant IDs and credentials are not in the record. The process completed, ordinary cleanup closed the owned window and endpoints, and its temporary profile and generated WAVs were removed.

**Offline preflight, not live evidence:** a separate scripted response reached the listener and a visibly rendered local Self caption plus its loopback OSC output. Initial fixture/setup attempts failed (binding length, evolving fixture constructor/import and a cleanup exception); the complete isolated preflight and live run subsequently completed. No live retries beyond the two natural provider connections in the single trial.

**Not measured:** live pre-seal/multiple-fragment or repeated-text behavior, a separate live stop/roster/Rolling case, API billing, actual VRChat rendering, remote caption/MT, internet transport, or boundary words clipped/replayed by mixed Peer recognition. Fallback here was a real session routing decision, not actual recovery of game audio. No lossless fallback, regional-network, fragment-frequency, or general latency claim follows.
