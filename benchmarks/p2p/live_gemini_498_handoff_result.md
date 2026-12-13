# #498 live Gemini: sharing resumed on the next utterance

One owner-approved trial on the current sender used two real `gemini-3.5-transcribe-live` sessions. The sender was ready **461 ms after the next Self VAD onset** and the controlled listener was direct **854 ms after onset**. The old provider was still open when the listener admitted the first fresh text. The [65.191 s historical baseline](live_gemini_498_result.md) waited for provider idle retirement; this trial did not. Neither result is a latency guarantee.

The synthetic room changed during “Purple lanterns light the quiet garden.” The app revoked outgoing publication immediately; the listener switched to fallback within 1 ms. New speech was queued **14 ms after the old local seal**, without waiting for native text or closing the predecessor. The gap between the two synthetic speech signals was **576 ms**, including ordinary Self silence detection.

| Observed boundary | Since room cutoff | Since fresh VAD onset |
|---|---:|---:|
| Last old speech sample above the fixture’s silence threshold | 1.694 s | — |
| Old VAD seal / written audio-end fence | 2.231 s | — |
| Start of fresh synthetic speech signal | 2.270 s | — |
| Fresh gated onset; old writer becomes read-only | 2.307 s | 0 |
| Old native text reached ordinary Self / decoded translated OSC packet | 2.624 / 2.626 s | 317 / 319 ms |
| Fresh sender ready on its first successfully mapped audio | **2.768 s** | **461 ms** |
| Listener direct | **3.161 s** | **854 ms** |
| First fresh text admitted by listener | **5.060 s** | **2.753 s** |

From the fresh **speech signal** rather than the VAD onset, sender-ready took 498 ms and listener-direct 891 ms. Ready-to-direct took 393 ms. “Green” arrived as part of the whole native unit “Green marbles roll across the floor.”; there is no independent first-word timestamp.

**Old text was preserved, not shared.** The predecessor returned the purple-lantern sentence 315 ms after writer handoff, while the successor was connecting, 146 ms before it became ready. Its native ID appeared on ordinary Self and its translated chatbox enqueue. The owned loopback sink received `Read: Purple lanterns light the quiet garden.` The [native Flet Self window](live_gemini_498_handoff_live_old.png) rendered both lines. The sender did not publish this ID and the listener did not receive it. The green-marbles source then reached the listener once with its unmodified ID and text; its ordinary translation reached OSC and the [Self window](live_gemini_498_handoff_live_fresh.png). The warm-up unit had also reached both paths. All three native receipts followed local seals, with no `finished` flag. This run did not observe an old result arriving *after* fresh text.

**No audio replay.** Successful PCM writes covered adjacent 16 kHz capture intervals: old `[11968, 99840)` and fresh `[99840, 151552)`. Both were contiguous, with zero overlapping or missing samples at the handoff. The 8,000-sample VAD pre-roll for the fresh piece, `[91840, 99840)`, had already gone to the old stream and was not sent again. The cutoff was at sample 63,687 (rounded up). A pre-send guard against duplicate or pre-cutoff successor samples was never triggered. A total of 279,168 PCM bytes, including synthetic silence, went to the SDK. Both sessions closed normally at trial shutdown, after fresh delivery.

**Setup and limits.** Three trimmed local Windows TTS clips (5.536 s total), timestamped capture, ordinary bundled Silero VAD and scoped Self adapter, configured Gemini credential, local controlled Self MT and OSC. Two production sharing-session owners exchanged serialized frames in process; the receiving owner admitted originals to a controlled sink, not a remote MT/display. Window readbacks are from the actual application desktop renderer; VRChat was not used. No microphone, account logs, user settings changes, Workers or non-Gemini remote provider. The temporary profile, WAVs and owned processes were cleaned up. An earlier offline preflight used scripted responses, including an old response after successor connection; those are not live timing data.

[Sanitized ordered observations](live_gemini_498_handoff_observed.json). Branch `issue-498`, working files based on `571467db359d`, checkout `src` first in locked Python 3.14. Launch Git blobs: `scoped_engine.py` `a9e4fa2fc9e6`, `peer_sharing/sender.py` `7409bd5f62d5`, `stream_input.py` `f4340c6d0618`, `gemini_transcribe.py` `4ac9f9646088`, `runtime/self_capture.py` `b081c1f9b7ae`, `peer_sharing/session.py` `43b223aaeeec`, `services/peer_sharing.py` `b2f6b55167a6`, `translation_channel_callbacks.py` `3b0419895ed5`, `self_translation_channel.py` `6e1d7cdcb4c5`.
