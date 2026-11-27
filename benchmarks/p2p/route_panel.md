# Route panel: direct original vs Peer recognition through VRChat (one PC)

Investigation [#497](https://github.com/kapitalismho/PuriPuly-heart/issues/497), input to the deferred [#498](https://github.com/kapitalismho/PuriPuly-heart/issues/498). Follows the [owner policy](https://github.com/kapitalismho/PuriPuly-heart/issues/497#issuecomment-7214970163). This panel replaces the strict exact-word gates of the earlier [voice-delay smoke](voice_delay.md) and [segment panels](segment_original_panel_results.md) with one large capture, scored several ways. No app change, MT, P2P transport or paid call.

## Question

When a speaker's Puri sends its own recognized text directly, how much earlier does it arrive, and how much more accurate is it, compared with a listener's Puri recognizing the same speech from VRChat audio?

## Setup

- One PC, two VRChat desktop clients (`--profile=0` speaker A, `--profile=1` listener B) in the owner's private Invite instance. A's microphone is VB-CABLE Output. B is muted.
- **Self route:** CABLE Output captured over WASAPI. This is what the speaker's Self capture would hear.
- **Peer route:** B's process audio captured with the app's ProcTap process capture. This is what the listener's Peer capture would hear.
- Stimuli come from the frozen ASR benchmark inputs (`benchmarks/asr/inputs`):
  - English: AMI IHM, 120 clean and 30 noise-15 dB clips.
  - Japanese: IngCrowd, 120 clean and 30 noise-15 dB clips.
  - One 120 s natural-conversation window per language.

  Each clip is level-normalized to −26 dBFS active RMS (peak ≤ −1 dBFS) and played with a 1.5 s gap. The audio is played in blocks of about 110 s.
- **Clock:** both streams use `perf_counter_ns` callback stamps. Each stream's sample timeline is the lower envelope of (stamp − cumulative samples / rate), which removes per-callback scheduling delay. Drift is reported.

## Measurements

1. **Voice delay D.** For each clip, cross-correlate the 1 ms-hop, 10 ms RMS envelopes (lag 0–1.5 s). Also measure onset and end lag on −30 dB activity. A clip is scored only if r ≥ 0.8.
2. **Signal damage through VRChat.** Head trim, tail trim, mid-speech dropout and level change, each after removing D.
3. **Accuracy.** Run Granite 470M (en, ja) and Parakeet-ja (ja) through `benchmarks/asr/run.py`, and Gemini Transcribe Live through `route_panel_gemini.py` (app live config, real-time paced), on three versions of every clip: source file, Self route and Peer route. Report pooled WER (en) or CER (ja), empty outputs, and per-clip paired counts of Peer worse, better or same than Self.
4. **Endpoint timing.** Run Silero VAD with Self settings (0.3/0.2, 500 ms hangover) on both routes, on the shared timeline. Report the seal delta (Peer − Self), splits and misses. The modeled lead at zero text delay is the seal delta plus the Peer decode time minus the Self decode time. Report wins at +0/50/150/300 ms of one-way text delay.
5. **Hangover decay on natural speech.** Over the same VAD probabilities, compare 500 ms with 500 ms plus decay (192 ms after 4 s). For each long turn, report how much earlier the first piece is sent, and how many pieces there are.

## Limits

- Both clients share one PC and one VRChat server round trip. This is not a remote listener, and WAN text delay is not measured: it only enters as a subtraction.
- Peer's production endpointing (Smart Turn, 512/800 ms seals) is replaced by the Self VAD on both routes, which gives Peer the same rule. Production Peer seals at ≥ 512 ms, so the short-utterance gap can only be larger. Peer's long-speech cut rules can narrow the long-speech gap.
- Recognizers: local Granite 470M and Parakeet-ja, plus Gemini Transcribe Live (`gemini-3.5-transcribe-live`) as the only cloud recognizer.
- The loudness that B's capture receives depends on B's VRChat volume settings.
- Raw captures stay in `C:\tmp\puri-route-panel` and are not committed.

## Reproduce

Use the same owner setup as the [voice-delay runbook](voice_delay.md#who-does-what): two profiles in a private Invite instance, A's microphone on CABLE Output, B muted. Capture only after the owner confirms it. Use the main checkout's Python and prepared ASR data. Run from this worktree:

```sh
PY=<main>/.venv/Scripts/python.exe; DATA=<main>/benchmarks/asr/data; OUT=C:/tmp/puri-route-panel/full
PYTHONPATH=src $PY -B -m benchmarks.p2p.route_panel_capture --data-root $DATA --output $OUT
# natural windows only: add --sets en-natural ja-natural and a separate --output
cd benchmarks/p2p
$PY -B route_panel_align.py $OUT
$PY -B route_panel_extract.py $OUT --inputs ../asr/inputs --data-root $DATA
$PY -B route_panel_vad.py $OUT
# local ASR: benchmarks/asr/run.py --mode primary --inputs $OUT/asr-inputs --data-root $OUT/asr-data --output $OUT/asr-results
$PY -B route_panel_gemini.py $OUT --language en --concurrency 4 --env-file <main>/.env.local
PYTHONUTF8=1 $PY -B route_panel_report.py $OUT
```

Notes:
- The capture writes the stimulus, reference, listener and timing files per block.
- The Gemini runner reads only `GEMINI_API_KEY` from the environment file. Rerunning it resumes unfinished rows.

## Results, 2026-11-27

Capture: 15 clip blocks (300 clips) plus 2 natural windows, all with valid captures. The first natural-window attempt had one listener arrival gap over 60 ms and was re-recorded. Listener clipping was negligible (at most 4 ppm of samples ≥ 0.97). Summaries: [clips](route_panel_report_clips.json), [natural](route_panel_report_natural.json).

### Voice delay D

| Set | Scored | Median | p10–p90 | Onset / end median |
|---|---:|---:|---:|---:|
| en clean | 88/120 | 407 ms | 384–432 | 405 / 418 |
| en noise15 | 27/30 | 407 ms | 390–423 | 408 / 414 |
| ja clean | 107/120 | 408 ms | 391–431 | 406 / 419 |
| ja noise15 | 28/30 | 409 ms | 388–424 | 408 / 420 |

The block medians stayed between 398 and 411 ms over 30 minutes. Head and tail trimming medians were within ±11 ms. Mid-speech dropout had a median of 0–0.3% of speech, and the Peer route was about 9 dB louder. Clips with r < 0.8 were short or quiet; they were not scored, not dropped from the accuracy panel.

### Short-utterance timing (Self VAD on both routes)

Lead is the seal delta plus Peer decode minus Self decode. Positive favors direct.

| Set / recognizer | Median lead | Wins at +0 / +150 / +300 ms text delay |
|---|---:|---:|
| en clean, Granite | +426 ms | 118 / 117 / 112 of 120 |
| en noise15, Granite | +435 ms | 29 / 27 / 27 of 30 |
| ja clean, Granite | +420 ms | 120 / 120 / 120 of 120 |
| ja noise15, Granite | +451 ms | 30 / 29 / 29 of 30 |
| en clean, Gemini | +417 ms | 110 / 107 / 85 of 120 |
| en noise15, Gemini | +533 ms | 27 / 24 / 20 of 30 |
| ja clean, Gemini | +440 ms | 120 / 116 / 103 of 120 |
| ja noise15, Gemini | +474 ms | 30 / 29 / 26 of 30 |

The seal delta minus D had a median of +10 to +44 ms, so the lead is almost entirely the voice leg. Gemini latency is the time from stream end to the last returned text (negative when all text arrived before the end), so its spread is wider.

### Natural speech (120 s per language): when each spoken moment's segment is sealed

Values are the Peer minus Self availability difference at 50 ms steps over annotated speech, with D = 407 ms. The percentage is the share of moments where direct is earlier.

| Comparison | en median (share) | ja median (share) |
|---|---:|---:|
| Self + decay vs Peer + decay | +387 ms (87%) | +433 ms (85%) |
| Self + decay vs Peer, no decay | +643 ms (87%) | +785 ms (98%) |
| Self, no decay vs Peer, no decay | +387 ms; p10 −1,309 ms, worst −8.7 s | +369 ms; p10 −11.2 s |
| Decay inside Self | 0.3 s earlier median, up to 3.9 s | 3.1 s earlier median, up to 20 s |

VRChat audio made the VAD split more often:
- en: 25 Self segments vs 30 Peer segments.
- ja: 8 Self segments vs 11 Peer segments.

Without decay, Self holds long turns that Peer has already split. Decay removes most of that reversal.

### Accuracy (WER en, CER ja; filler-insensitive rate in parentheses)

| Recognizer, set | Source | Self route | Peer route | Paired: Peer worse / better |
|---|---:|---:|---:|---:|
| Granite en clean | 6.8 (5.9) | 8.7 (7.2) | 17.6 (11.3) | 33 / 8 |
| Granite en noise15 | 7.6 (6.5) | 10.7 (8.1) | 15.9 (10.4) | 7 / 3 |
| Granite ja clean | 22.2 | 20.4 | 24.1 | 31 / 6 |
| Granite ja noise15 | 22.1 | 20.3 | 24.2 | 10 / 4 |
| Parakeet ja clean | 14.7 | 14.2 | 15.6 | 20 / 8 |
| Parakeet ja noise15 | 15.4 | 15.4 | 16.6 | 6 / 1 |
| Gemini en clean | 17.3 (11.8) | 18.7 (13.4) | 19.4 (14.1) | 22 / 11 |
| Gemini en noise15 | 14.3 (9.5) | 20.4 (15.6) | 22.0 (18.2) | 10 / 3 |
| Gemini ja clean | 15.3 (13.2) | 14.3 (12.2) | 16.9 (15.5) | 22 / 10 |
| Gemini ja noise15 | 15.0 (14.0) | 15.2 (14.4) | 17.9 (17.9) | 9 / 3 |

The Peer route was worse in every cell. The Gemini English gap is small. Typical Peer errors are substituted or dropped words (`it probably will` → `I probably will`, `Pick` → `Big`), plus a few hallucinated fragments. Part of the English Granite gap is dropped disfluencies, which is why the filler-insensitive gap (7.2 vs 11.3) is smaller than the raw gap.

For Gemini:
- The first pass had a harness bug: the client stopped waiting at stream end when the last text was over 2.5 s old, which cut 61 long English clips. Those results were discarded, and the table is from a full rerun that waits 2.5 s after the later of stream end and the last text.
- Retried quota failures (1011) until all 900 rows succeeded.
- One pass per clip; Gemini output is nondeterministic.
- Do not compare Gemini with Granite on English. IBM lists AMI among Granite's training data, and Granite reproduces AMI transcript conventions (`t. v. s`, `colouring`, word fragments), while Gemini normalizes them (`TVs`, `-3 + 2`, dropped fragments). Gemini also dropped the opening words of 5 of 91 four-word-plus source clips (Granite: 1). On Japanese, Gemini beats Granite.

### Limits

- One PC and two clients, so this is not a remote listener. WAN text delay is applied only as a subtraction.
- Peer endpointing is modeled with the Self VAD on the Peer stream. Production Smart Turn and the 5 s/128 ms and 6 s cut rules are not modeled; they would narrow the long-speech gap.
- Clips are level-normalized. B's playback volume sets the Peer level.
