# R1-E1 · Silero on annotated conversation and a paced local recognizer

**Finding:** Silero 6.3 is a credible candidate, not an equivalent drop-in. In the noisy English excerpt it detected more frames inside annotated turns and produced more segments. Through the actual local Self recognizer a shorter, fully transcribed excerpt yielded fewer word edits but six final events where 6.2.1 produced four. Do not infer a general accuracy or latency improvement. Changing Python ONNX Runtime was not necessary for this result.

## Frozen inputs and controls

- Windows x64; app source `0c3c558c4cf235d58c33680846f1c4fc6df572cc`; CPython 3.14.10, NumPy 2.5.1, CPU provider. Same `SileroVadOnnx` and `VadGating` as `benchmarks/asr/replay.py`; start/continue 0.30/0.20, 500 ms pre-roll and hangover, fresh state, 512 samples of mono 16 kHz float32 per call. These are the **benchmark Self settings**, not all capture modes or user settings.
- Baseline graph SHA-256 `1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3`; candidate `f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31` from [upstream at 63d4a2a](https://raw.githubusercontent.com/snakers4/silero-vad/63d4a2a7bfce8cd9bb39ed8fa0afcb5236d73e01/src/silero_vad/data/silero_vad.onnx). No retuning or mutation of the installed app.
- Pre-existing benchmark inputs: AMI Consortium (Carletta et al., 2005), ES2004d, CC-BY-4.0; IngCrowd Inc., Japanese themed dialogue 01, CC-BY-NC-4.0, local noncommercial research only. No audio distributed. [English replay manifest](https://github.com/kapitalismho/PuriPuly-heart/blob/0c3c558c4cf235d58c33680846f1c4fc6df572cc/benchmarks/asr/inputs/replay-en.json) and [Japanese replay manifest](https://github.com/kapitalismho/PuriPuly-heart/blob/0c3c558c4cf235d58c33680846f1c4fc6df572cc/benchmarks/asr/inputs/replay-ja.json) identify the recordings, human turn intervals, noise recipe and checked WAV file hashes. Each language contributes **one distinct 32 s window**; `noise15` is the same speech with the benchmark's 15 dB noise, not a second conversation.

## Gate evidence

Values are **6.2.1 → 6.3**. An observation is `gate.last_observation_was_speech`, not the padded audio delivered to ASR. The mask is the union of all annotated turn intervals covering the frame midpoint; natural pauses and unannotated sounds exist, so these are not phoneme recall/false-positive rates. `Start` counts actual `SpeechStart` events without forcing EOF. Repeat on Python ONNX Runtime 1.32.0 in a separate process with the same graphs, NumPy and PCM: **all table counts were unchanged**. This does not test the Smart Turn graph.

| First 1,000 frames (32 s) | Active inside annotated turns | Active outside annotated turns | Starts |
|---|---:|---:|---:|
| English, clean | 584 → 634 / 888 | 15 → 11 / 112 | 10 → 9 |
| English, noise15 | 442 → 497 / 888 | 13 → 4 / 112 | 6 → 10 |
| Japanese, clean | 823 → 823 / 883 | 24 → 16 / 117 | 2 → 2 |
| Japanese, noise15 | 810 → 798 / 883 | 33 → 22 / 117 | 3 → 3 |

Neither graph completely missed a fully contained, lexically referenced turn by the weak criterion “at least one active frame” (4 English and 12 Japanese turns, each under both noise conditions). This does not establish complete words or intact endings.

## Does a different endpoint change recognized text?

Use only the first 14.080 s (440 frames) of **English noise15**: four completely annotated lexical turns and a gap before the next interval whose reference is unavailable. ONNX Runtime 1.28.0 for both. The maintained `benchmarks/asr/replay.py:replay` paced PCM at 1× through the real Self gate, scoped offline recognizer, FIFO and terminal-event consumer. Fresh app adapter, process and isolated profile per arm. Both used the same installed 2.12.0 `PuriPulyHeartASRWorker.exe` (SHA-256 `b068e54cd53da7a0218cf8b56a3ad3330d063008c84f1a66baf962388a6b0499`), effective **CPU**, and Granite-470M multilingual Q8_0 weights (SHA-256 `f3efdc05b85b3a764bb5bb7022e69f61cafcecc11605c881c6396a6ed07ec91b`). No native engine or model change outside the VAD graph. This is not a full 2.13.0 packaged host.

| Silero | Final events | Reference words | Word edits | Reference ends covered by nonempty finals | Failed / expired / dropped / empty |
|---|---:|---:|---:|---:|---:|
| 6.2.1 | 4 | 35 | 20 | 4/4 | 0/0/0/0 |
| 6.3 | 6 | 35 | 16 | 4/4 | 0/0/0/0 |

Both consumed the complete clip, drained to zero pending jobs and had no stop reason. Word edits use `benchmarks/asr/score.py:accuracy` on the concatenated annotated references and chronological final texts, including any repetitions or omissions introduced by splitting. This single noisy sample shows a tradeoff; it does not score speaker attribution, displayed subtitle quality or microphone-to-screen latency.

## Replay procedure

1. At the source revision above, use `benchmarks/asr/README.md` to locate prepared data, retain its licenses, and match each WAV byte-for-byte against `manifest['sha256'][variant]`. Convert PCM16 to float32 by division by 32768. For each model and WAV, construct a new `VadGating(SileroVadOnnx(model), sample_rate_hz=16000, ring_buffer_ms=500, speech_threshold=0.3, continuation_threshold=0.2, hangover_ms=500)`. Feed the first 1,000 consecutive 512-sample frames via `process_chunk`; count `SpeechStart` and active observations inside/outside `[offset_s, offset_s+duration_s)` for midpoint `(index+0.5)*0.032`. Run the same matrix with each exact ORT version; use the CPU provider, one inference thread.
2. For the connected check, clone the English manifest in memory, set `duration_s=14.080`, retain turns starting before the cut and assert they end within it and have references. Read the first `440*512` samples as **PCM16 bytes** from `noise15`; no amplitude change or injected gaps. Put each candidate graph at `<scratch-root>/src/puripuly_heart/data/vad/silero_vad.onnx`, the path read by `replay`. Other imports must resolve to the unchanged source revision.
3. Create `ModelAdapter(models['granite'], 'en', model_cache, model_cache, worker)`, call `initialize()`, then `await replay(adapter, manifest, pcm, scratch_root, 'noise15', out_jsonl)`; close the adapter. Score `accuracy(' '.join(references), ' '.join(final_texts), 'en')`. Record source duration, effective native device, event counts and drain state. No home/profile data, LAN, microphone, cloud, translation, rendered UI, or personal speech is part of this path.

## Korean one-word control

The separate tracked `src/puripuly_heart/data/diagnostics/eung.wav` (SHA-256 `fcbbaa5b5a548685cc6107a0b62ea43a238e0bb5570201237baaf0e9b0a03ffc`) has the expected transcript `응` in `tests/integration/test_fun_asr_language_hint_integration.py`. Resample mono PCM at 22,050 Hz to 16 kHz with `scipy.signal.resample_poly(x,320,441)`, prepend 5,120 zero samples and append 12,800, quantize back to signed PCM16 with nearest-integer rounding. Compare original gain and −18 dB relative to the original (`10**(-18/20)` applied before padding/quantization). Same 1× replay and worker as above, but use unchanged `fun-asr-mlt` CPU model, `ko-KR` backend hint and ORT 1.28.0. Fresh scoped session and gate each time, same resident native model. At original gain **both produced one `응`**; at −18 dB **both produced one `응.`**, no failed, dropped or empty events and no pending jobs in any arm. One existing project fixture does not qualify Korean conversational accuracy.

## ONNX Runtime cross-check on natural pauses

To distinguish controlled Smart Turn flips from ordinary examples, compare Python ORT 1.28.0 and 1.32.0 on six AMI ES2004d English turn endings. Hold the Smart Turn v3.2 CPU graph fixed; score the original `Mix-Headset.wav` from first annotated word start through **224 ms of original audio after the last word ends**, without splicing or inserting silence. Use the word and segment tiers in AMI manual 1.6.2 (`annotation_sha256` and full source WAV hash in the English replay manifest); no inference output informed selection. In chronological order after 10 s, take the first six annotated segments with 0.5–3.5 s first-to-last word duration, at least 0.8 s until the next annotated word by any speaker and no other speaker's word overlapping the selection. Window IDs (`ES2004d.sync.*`) and baseline → candidate `SmartTurnOnnxInference.predict` scores: `3` 0.9076→0.9042; `1034` 0.8171→0.8111; `316` 0.5588→0.5588; `318` 0.9660→0.9634; `9` 0.9425→0.9381; `322` 0.0053→0.0055. All six input PCM hashes matched between processes. **0/6 crossed 0.75** (four above on both, two below on both). This is a model-wrapper check, not a live Peer decision. The same recording supplied no isolated qualifying internal same-speaker continuation under the stricter 512–800 ms within-segment gap rule and early-age limit; those cases are not scored here. A natural annotated segment ending is also not a human judgment of semantic completeness. These six non-flips do not negate the separate controlled Peer-policy flips or establish their incidence in real conversations.
