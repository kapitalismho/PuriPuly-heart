# #542 experiment — Python ONNX Runtime 1.28.0 vs 1.32.0

**Keep 1.28.0; defer 1.32.0.** The candidate ran all three examined inference paths. Silero and the native photo masks matched, but Smart Turn is **not behaviorally equivalent**: it changes actual Peer delivery timing with the same model, features, and eligible settings. This was an experiment, not adoption. Do not change the threshold, model, Rust `ort` binding, or Sherpa to compensate on this evidence.

[Stage 1 decision: NAT-ORT-PY](native-runtime.md#nat-ort-py--nat-sherpa--defer-separate-dll-and-japanese-asr-changes). Product `0c3c558c4cf235d58c33680846f1c4fc6df572cc` (2.13.0); experiment checkout `3229e8cb0d709d8a6f1864979116c932142ba7e9` adds only the audit. Windows x64 10.0.26300, AMD Ryzen 7 9800X3D, CPython 3.14.10 x64, NumPy 2.5.1, uv 0.13.6. Both wheels were exact PyPI `cp314-cp314-win_amd64` artifacts. Audio children ran `-I -S -B` with a System32-only `PATH`, isolated profile/environment and NumPy/OpenMP thread caps of 1, explicitly importing checkout source and the selected temp wheel. Neither normal application startup, audio devices, discovery, providers, credentials nor telemetry ran. Only the native photo renderer used D3D/DirectWrite for the offline composition; this is not a GPU-ORT test.

## Smart Turn — decision and logit changed

The [real inference wrapper](../../src/puripuly_heart/core/audio/smart_turn.py) used its normal 16 kHz, 8-second input preparation, NumPy log-mel frontend, sequential `CPUExecutionProvider`, 2 intra-op / 1 inter-op thread, force-spinning-stop option and `ORT_ENABLE_ALL`. Model bytes did not change: `smart-turn-v3.2-cpu.onnx` SHA-256 `2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f`. All paired mel tensors in the diagnostic had identical float32 `[1,80,800]` bytes. The graph's output **named** `logits` is actually after `Sigmoid`. To verify what changed, a diagnostic copy of each already optimized graph exported the dequantized **pre-Sigmoid** output as well, reloaded with further optimization disabled. This yielded the same final scores as the normal application graph while directly exposing the differing logits.

| Frozen source input | Mel tensor SHA-256 (both wheels) | Pre-Sigmoid logit: 1.28 → 1.32 | Application score: 1.28 → 1.32 |
| --- | --- | ---: | ---: |
| Entire synthetic WAV trimmed to the first/last nonzero samples (`[643:50400]`) | `b93e82c78666ffab39c904fd9b0f761b8b48bb91813bfa1c4ff398f2b9dfcf11` | 0.393872 → 1.142228 | 0.597214 → 0.758089 (below → above 0.75) |
| First 3,008 ms of trimmed speech, then 224 ms of zero samples | `12557c15899738d10785bbb9b876cc8060a00d654445c2d46c4221e4d600a66d` | 1.260390 → 0.787744 | 0.779093 → 0.687347 (above → below 0.75) |

The first flip is a wrapper result, not evidence of when Peer would end that exact clip. The second flip **was exercised through the real** [listen-delivery controller](../../src/puripuly_heart/core/audio/listen_delivery.py), `SmartTurnInferenceOwner`, VAD gate and segment ledger. The probe supplied controlled VAD observations (94 voiced 32-ms chunks, then observed silence), real audio spans and a controlled monotonic clock. It waited at the 224 ms probe point for the actual owner result so both scores were timely and comparable; this controls deadline eligibility, not wall-clock latency. No recognizer transport was used.

- **Eligible manual English:** `smart_turn_language_profile` returned `on`, threshold `0.75`; one completion was delivered before the 512 ms decision point. On 1.28.0, the segment stayed open until 512 ms of observed silence, then sealed (`delivery_pause`, `smart_turn_incomplete=false`, “Turn complete”). On 1.32.0, the same segment remained open at 512 ms, then sealed at 800 ms (`delivery_pause`, `smart_turn_incomplete=true`, “Continue speaking”). That is **288 ms more observed silence for this case**, not 288 ms of measured latency and not an immediate end at the time the score arrives.
- **Ineligible manual Bulgarian control:** `unsupported_language`, no inference or Smart Turn decision; both wheels used the configured 500 ms fallback hangover, observed as a seal at 512 ms on 32 ms frames. Source policy also enables auto language and supported manual languages. Results that are missing, failed, stale or too late cannot extend the pause on the strength of a low score; older open segments have separate deadline/pause rules. This was the timely, eligible short-segment path, not a check of those other flows.

The delta exceeds an absolute score-equivalence tolerance of `1e-5` and the application decision flips in **both** directions across these two inputs. The nine-case wrapper probe (full, trimmed, three cuts, tail, longer-than-window, silence and a seeded noise/tone) was exactly repeatable across five calls per case and two fresh processes per wheel. The large trimmed delta was `+0.160874`; the delivered pause-case delta was `−0.091747`. Other controls were useful but not ground truth: silence returned `0.987037` on both, and untrimmed speech returned `0.974008 → 0.968528` without a threshold flip. Smart Turn sees a pause in an admitted segment, not an arbitrary silence-only VAD input. These synthetic probes show genuine numerical and policy changes; **neither score is established as the true endpoint**, and the fixture set does not estimate improvement, false ends, or delays in conversational audio. The direct wrapper also rejected 8 kHz without breaking the following valid calls, and rejected inference after close.

**CPU/GPU and quantization boundary.** Both wheels advertised Azure and CPU EPs; only CPU was selected and observed for these sessions. No CUDA, TensorRT, DirectML, other vendor CPU or x86-32 result. The input graph is QDQ (`QuantizeLinear`/`DequantizeLinear` around float ops); at Extended/All both optimized graphs have the same visible quantized operator counts (3 `com.microsoft::QGemm`, 34 `QLinearMatMul`, 2 `QLinearConv`, 4 `QLinearSoftmax`). QGemm and 26 of those MatMuls use U8 activation zero points and S8 weights; the other eight MatMuls have U8 zero points on both sides. Microsoft's [x86-64 performance warning is specifically for S8S8 QOperator](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html#data-type-selection); it is **not** a distinct provider and does not explain this result. The AMD system exposed AVX2, AVX512F and AVX512VNNI; Microsoft separately discusses U8S8 saturation on non-VNNI x64, but this probe did not trace MLAS dispatch or establish a saturating instruction. The trimmed case differed even at Disable/Basic (`0.779093 → 0.828564`, both above the threshold), with a larger/different decision impact at Extended/All (`0.597214 → 0.758089`). Neither changing optimization level nor blaming one fusion/kernel is justified by those observations.

## Silero, native photo, and package checks

- **Silero 6.2.1.** The real Self VAD adapter loaded `SileroVadOnnx`, with a 16 kHz / 512-sample stream, 500 ms pre-roll and hangover, onset/exit probabilities 0.30/0.20. Its bundled ONNX SHA-256 was `1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3`. Four reset/replay cycles per process (two fresh processes per wheel) reproduced all 477 probabilities exactly across versions (max absolute delta **0**, peak 0.9999974), and all 228 gating events matched after normalizing UUIDs. Five observed onset/end pairs at zero-based chunks `22/73, 83/129, 190/241, 251/297, 304/328`; the noise/tone-only negative input produced no events. This is synthetic gating parity, not microphone/recognition or broad VAD quality.
- **Actual native photo child.** Built the unchanged overlay binary (`ort`/`ort-sys` `2.0.0-rc.10`, API 22), Cargo 1.99.1, locked Windows debug build in temp. `PuriPulyHeartOverlay.exe` SHA-256 `a8235099998c3382902e45e0c54390043959d300e3b97c48c7c0aca9848b62c3`. Ran `--role photo --offline` with absolute paths, [pinned 48,103,781-byte mask model](native-assets.md#nat-photo-model--keep-bytes-resolve-redistribution-provenance-and-integrity-medium-confidence-on-provenance), the same 640×360 synthetic PNG and two supplied text blocks. Model SHA-256 `bfe95d72db1eea72101074293c8d27b77eb87663fa48a23e8258e59249510bcf`; PNG SHA-256 `72a0314dcf85f28cab9c7e6480e19975ecd1af7ecd90b73f0b165dd0b9f2228f`. Observed the expected wheel's canonical `onnxruntime.dll` loaded in each of four fresh native processes (two per wheel); no shared-provider DLL observed there. The CPU MaskProcessor and production image pipeline ran; all four children exited 0 with `photo_offline_complete`, two blocks and one original upload. All seven **decoded** image artifacts were pixel-identical (zero differing channels; both core masks had IoU 1.000, with 2,003 and 2,402 nonzero pixels). Both erase patches had nontrivial alpha, erased differed from original, and composite differed from erased. A missing explicit DLL path with a valid candidate DLL still present in the same `capi` directory failed closed (no ORT module or composite, `mask_runtime_unavailable` then `image_processing_failed`, exit 1); a fresh candidate child with the right path recovered. This is the real native process and pipeline through the supported offline entry point, not a verified app-supervised OpenVR launch, headset/display, camera, or provider result.
- **Separate native identities.** Python audio sessions loaded the selected wheel's `onnxruntime_pybind11_state.pyd` and `onnxruntime_providers_shared.dll` from its `capi`, with no standalone `onnxruntime.dll` mapped during the audio observation. The photo child used the standalone DLL. Separate fresh Python processes explicitly loaded the *staged DLL* (without importing Python ORT): `OrtGetApiBase()->GetVersionString()` gave 1.28.0 / 1.32.0; `GetApi(22)` and `GetApi(28)` were non-null for both, `GetApi(32)` was also non-null on 1.32.0. Baseline API 32 was not requested; non-null tables do not themselves establish all API behavior.
- **Packaging.** Ran the maintained [pruner](../../src/puripuly_heart/release_evidence/native_packaging_pruning.py) on isolated real wheel trees: ORT, NumPy 2.5.1, SciPy 1.18.0 and Sherpa core 1.13.8 for RECORD-owned duplicate cleanup only, no Sherpa import/decode. The current pruner accepted 1.28.0 and rejected 1.32.0 before removals (`pruning requires exactly the qualified onnxruntime 1.28.0 wheel`). Changing only the allowlisted version **in memory** for a disposable staging process let 1.32.0 pass. Both successful runs removed 1,111 files including all three identical Sherpa `Scripts/` DLL copies, rewrote the same three owners' RECORDs, preserved their canonical counterparts and both ORT CAPI DLLs, and left no obsolete `_runtime/local_qwen` copies. Independently verified the native files, license and notices against the exact wheel bytes and RECORD. Appending one byte to the trial shared-provider DLL was rejected before removals; restoring the exact file then passed. This is not a release pipeline, built installer, installed manifest, or full license review.

| Wheel or member | 1.28.0 SHA-256 | 1.32.0 SHA-256 |
| --- | --- | --- |
| `.whl` | `f2a3b9e30ce880d4ca54999cb313569e36da4f62eefe25f87be18f43e9a3a4d5` | `2b08ee990d00ab2ee129c5e039f7339963335a4d76f5bd22bfb4f896ae1cec0a` |
| `onnxruntime.dll` | `6788050502eeb1317e359c84339a6b7d67635e96e231794f4e608c1c00aae058` | `f529520505e46ba357e8042bb690f30135b2df01f5ff674b8d069f8201e091e9` |
| `onnxruntime_providers_shared.dll` | `380f1b47bfbc7164742f9c6bedcd76f43768b1062968cc4bd9974f721bca6894` | `a3c19ef4c526f9d5f9275a6598ecac810189863c8503964ffaf2692c3be207c1` |
| `onnxruntime_pybind11_state.pyd` | `9e063f27008621d195aa034b428a7f27b7e9692cbc438a6e086bd55f553b072b` | `5a645357c5d8ea5a853b01a7dd7158d3b6b86bd9833f786868e63fe559f9f4ba` |

Wheel bytes: **14,093,738 → 17,123,630** (+3,029,892 bytes compressed; not installer-size delta). The base Python requirements were unchanged (`flatbuffers`, `numpy>=1.21.6`, `packaging`, `protobuf>=4.25.8`), as were the optional requirements. `LICENSE` bytes matched; `ThirdPartyNotices.txt` changed (331,175 → 341,120 B). Reconcile notices if ever selected.

**Timing (diagnostic only).** ABBA, two fresh children per wheel, on a shared machine with concurrent work and no isolation from scheduling/cache effects. Excluding the first repetition, `perf_counter_ns` measured one real `process_chunk` call (including gating) over 1,431 values/child, or one awaited Smart Turn `predict` (including feature extraction and thread scheduling) over 36 values/child. Per-child warm p50/p95 in ms: Silero A1 `0.116/0.173`, B1 `0.121/0.203`, B2 `0.119/0.214`, A2 `0.107/0.149`; Smart Turn `22.721/49.372`, `37.794/185.571`, `31.490/100.417`, `17.069/22.879`. Photo process launch-to-exit including graphics and artifact writes varied from 0.56 to 3.99 seconds. No speedup, stable slowdown, end-to-end latency, or CPU resource claim is supported.

## Reproduce in a fresh temp directory

At the audit revision, from the repo root, use CPython 3.14.10 x64 and verify both wheel hashes above. This downloads only public inputs and creates only disposable output. Keep the project's ordinary app and installed package closed out of the probe, not modified.

```powershell
$repo = (Get-Location).Path
$root = Join-Path ([IO.Path]::GetTempPath()) ('ort542-' + [guid]::NewGuid().ToString('N').Substring(0,8))
New-Item -ItemType Directory $root | Out-Null
$py = uv python find 3.14.10
$env:UV_CACHE_DIR = Join-Path $root 'uv-cache'
uv --no-config pip install --python $py --target "$root\common" --only-binary ':all:' --no-deps --link-mode copy `
  numpy==2.5.1 flatbuffers==25.12.19 protobuf==6.33.6 packaging==26.3 `
  httpx==0.28.1 httpcore==1.0.9 h11==0.16.0 anyio==4.14.2 certifi==2026.10.23 idna==3.20 `
  sniffio==1.3.1 typing-extensions==4.16.0 requests==2.34.2 urllib3==2.8.0 charset-normalizer==3.4.4 `
  websockets==17.4 pillow==13.0.0 scipy==1.18.0 sherpa-onnx-core==1.13.8
foreach ($v in '1.28.0','1.32.0') {
  $wheel = "onnxruntime-$v-cp314-cp314-win_amd64.whl"
  $asset = (Invoke-RestMethod "https://pypi.org/pypi/onnxruntime/$v/json").urls | Where-Object filename -eq $wheel
  Invoke-WebRequest $asset.url -OutFile "$root\$wheel"
  if ((Get-FileHash "$root\$wheel").Hash -ne $asset.digests.sha256) { throw 'Wheel SHA mismatch' }
  uv --no-config pip install --python $py --target "$root\$v\site-packages" --no-index --no-deps --link-mode copy "$root\$wheel"
}
Add-Type -AssemblyName System.Speech
$s = [System.Speech.Synthesis.SpeechSynthesizer]::new()
try {
  $s.SelectVoice('Microsoft David Desktop')
  $format = [System.Speech.AudioFormat.SpeechAudioFormatInfo]::new(16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
  $s.SetOutputToWaveFile("$root\speech.wav", $format)
  $s.Speak('Please close the door. We are ready to go.')
} finally { $s.Dispose() }
Get-FileHash "$root\speech.wav"
```

Expected WAV SHA-256 `165ede5ac88e1a8130d9391d0f8a60541634550001fc1a3e6f799629e8ab4cc1`; 61,440 samples with a local desktop voice, no microphone or network TTS. Check the hash before comparing exact expected digits: Windows voice builds can differ. For a minimal score reproduction save the following as `$root\score.py` and run a **fresh** `& $py -I -S -B "$root\score.py" $repo $root $v` per wheel. Run children with only system-root/System32 and isolated temp/profile environment variables, plus `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1`.

```python
import asyncio, hashlib, sys, wave
from pathlib import Path
repo, root, version = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
sys.path[:0] = [str(root / version / 'site-packages'), str(root / 'common'), str(repo / 'src')]
import numpy as np
import onnxruntime as ort
from puripuly_heart.core.audio.smart_turn import (
    SmartTurnOnnxInference, bundled_smart_turn_onnx_path, prepare_smart_turn_audio,
)
from puripuly_heart.core.audio.smart_turn_features import compute_whisper_log_mel_features
assert (ort.__version__, np.__version__) == (version, '2.5.1')
with wave.open(str(root / 'speech.wav'), 'rb') as w:
    assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2)
    pcm = np.frombuffer(w.readframes(w.getnframes()), '<i2').astype(np.float32) / 32768
lo, hi = np.flatnonzero(pcm)[[0, -1]]
trim = pcm[lo:hi+1]
model = bundled_smart_turn_onnx_path()
print('model', hashlib.sha256(model.read_bytes()).hexdigest())
async def run():
    inference = SmartTurnOnnxInference(model)
    try:
        for clip in (trim, np.pad(trim[:48128], (0, 3584))):
            mel = compute_whisper_log_mel_features(prepare_smart_turn_audio(clip, sample_rate_hz=16000))[None]
            print(hashlib.sha256(mel.tobytes()).hexdigest(), await inference.predict(clip, sample_rate_hz=16000))
    finally:
        inference.close()
asyncio.run(run())
```

- **Policy:** Compose `VadGating(external_delivery_boundaries=True)`, `PeerAudioSegmentLedger`, `ListenDeliveryController` and real `SmartTurnInferenceOwner` using the [delivery fixture pattern](../../tests/core/test_smart_turn_delivery.py) without its scripted inference scores. Feed the 48,128 trimmed PCM samples in 94 voiced chunks, then 25×512 zero-sample chunks. Feed each actual gate event and then the span and its controlled acoustic observation to the controller. With `smart_turn_language_profile('manual','en')` and the model prepared, hold the clock after the seventh silent chunk until the real completion arrives, then continue. Check the *ledger seal* and `smart_turn_incomplete`, not just message text. Repeat with `bg` and verify no inference. To inspect pre-Sigmoid logit, serialize each CPU `ORT_ENABLE_ALL` graph to temp via `SessionOptions.optimized_model_filepath`, append graph output `linear_28_DequantizeLinear_Output` with the same shape/type as the final output `logits`, and reopen with `ORT_DISABLE_ALL`. Verify the unmodified score and `sigmoid(pre-Sigmoid output)` match the ordinary wrapper.
- **Silero:** Use `SelfCaptureVadAdapter(bundled_silero_vad_onnx_path, SileroVadOnnx, VadGating)`, config above, and pad the concatenation `(8192 zeros, WAV, 24576 zeros, 0.65*WAV, 64000 noise/tone samples, 24576 zeros)` to 512. Set `t = np.arange(64000, dtype=np.float64) / 16000` and generate noise/tone with `(np.random.default_rng(542).standard_normal(64000) * .003 + .012 * np.sin(2*np.pi*440*t)).astype(np.float32)`. Reset the gate between runs; compare `last_probability` and event order/payload with UUIDs mapped to onset order.
- **Photo:** Set `CARGO_HOME` below `$root`, then `cargo build --locked --manifest-path native/overlay/Cargo.toml --bin PuriPulyHeartOverlay --target-dir "$root\target" -j 2`. Copy vendored `openvr_api.dll` and its `.sha256` beside the built executable and the bundled Noto font into its executable-relative `puripuly_heart/data/fonts/`. Download from the pinned [model URL](https://huggingface.co/salee1233/mobilenetv4-text-seg-onnx/resolve/12c0ab260ba27a0bffb5d7a51ced06e36b04a1c0/mbnv4_text_seg.onnx) to temp and verify its hash. In Pillow, make a 640×360 RGB image of `(236,227,212)` with rectangle `(260,174,599,312)` filled `(36,48,64)`. Lay out `TEXT 42` at `(58,72)` with `(26,19,22)`, and `STATUS 7` at `(314,215)` with `(231,238,246)`, both 44 px Noto Sans CJK Medium (TTC face 0). Use [offline jobs](../../native/overlay/src/photo/offline.rs) with `max_size:[640,360]`, block IDs 0/1, boxes `[53,87,229,128]` / `[309,230,521,272]`, respective translations `Read this` / `상태 확인`, and the selected wheel DLL as absolute `runtime_path`. Run `PuriPulyHeartOverlay.exe --role photo --offline <job.json>` with a separate output directory each time. Enumerate the owned child's loaded modules with Windows PSAPI while it runs; compare decoded artifacts rather than timings or file metadata. For the negative control use an absent filename adjacent to the real DLL.
- **Pruning/ABI:** Into each separate stage's `site-packages`, copy the ORT install tree and NumPy, SciPy, Sherpa core wheel trees and dist-info (including the Sherpa `Scripts` copies). Call `prune_runtime_dependencies(stage)` in an isolated Python process; only for the candidate simulation set `_QUALIFIED_WHEELS['onnxruntime'] = ('1.32.0', 'cp314-cp314-win_amd64')` *after* observing the unmodified rejection. Compare DLL, extension and notice bytes against the archive, then load the standalone DLL by full path with `ctypes.WinDLL` and inspect `OrtGetApiBase`. No change to the approved policy file is implied.

Initial harness setup runs stopped on missing HTTPX/Requests imports, an interpreter lookup failure before the photo launch, and a missing destination `Scripts` directory before pruning; isolated setup was corrected before the observations above. The native build ran only the overlay target (five warnings in unchanged code). No app profile directory was created. The probe-owned temporary directory was removed; no personal recordings, photos, paths, tokens, or logs are retained here.

**If revisited:** First use the exact pinned graph and reviewed synthetic/labeled conversational pause and continuation fixtures across supported languages and representative Windows CPUs. Follow actual eligible Peer boundaries and results, including near 0.75, timely/late and unsupported controls. Require a deliberate acceptance of any changed false-end/delay profile before qualification; do not treat packageability as numerical equivalence. If eventually selected, update wheel/lock, pruner version and notices coherently, verify the release/staged/installed canonical DLLs and their consumers in fresh processes, and incorporate the independently owned Sherpa/ORT composition result. No Rust binding upgrade or Japanese ASR conclusion is made by this experiment.
