# #542 experiment — Silero 6.2.1 vs 6.3 on controlled Self and Peer audio

**Recommendation: keep 6.2.1 now; retain 6.3 as a separate, model-only candidate with ORT 1.28.0 unchanged.** At current thresholds, 6.3 recovered one very quiet synthetic word in all three paths and rejected a non-speech transient that opened Self with 6.2.1. It also committed a clear `Go` **192 ms later** in both channels, removed no intended-turn splits at matched settings, and still opened on the synthetic tones. Pre-roll preserved `Go` in this replay, but it does not undo the later start signal to downstream work. Don't lower thresholds on this fixture set or infer speech accuracy from it. Use the separate natural-corpus study and, if the owner later selects this model, an installed-app replay before replacing the bundle. Do not couple this candidate to ORT 1.32: the bounded cross-check below changed Smart Turn's endpoint on identical model input.

## What was exercised

- Windows x64, CPython 3.14.10, NumPy 2.5.1 and the **CPU** ONNX Runtime 1.28.0 wheel in an independent virtual environment. Source imported from checkout `3229e8cb0d709d8a6f1864979116c932142ba7e9`; replay sources and adapters had no diff from the [asset baseline](native-assets.md#bundled-endpoint-models-not-runtime-downloads). A = tracked `silero_vad.onnx` v6.2.1 (`1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3`); B = [v6.3 official current-name export](https://raw.githubusercontent.com/snakers4/silero-vad/63d4a2a7bfce8cd9bb39ed8fa0afcb5236d73e01/src/silero_vad/data/silero_vad.onnx) (`f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31`). Smart Turn remained the tracked v3.2 CPU asset (`2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f`). The runner verified all three files by hash. Upstream's [pause, short-speech and faster-end claims](https://github.com/snakers4/silero-vad/releases/tag/v6.3) are a different evaluation; this app does not call upstream `VADIterator` or `get_speech_timestamps`.
- The actual [Self](../../src/puripuly_heart/app/adapters/self_capture/self_capture_vad.py) and [Peer](../../src/puripuly_heart/app/adapters/peer_capture/peer_capture_vad.py) VAD adapters received identical defaults and only the model-path resolver differed between A/B. Replayed prepared 16 kHz mono frames through [`run_audio_vad_loop`](../../src/puripuly_heart/core/runtime/audio_vad_loop.py), the actual [Silero stream adapter](../../src/puripuly_heart/core/vad/silero.py), [gate](../../src/puripuly_heart/core/vad/gating.py), and, for Peer, the production segment ledger and [delivery controller](../../src/puripuly_heart/core/audio/listen_delivery.py). Read emitted event ranges and decisions at the capture-loop sink. Included fresh sessions with zeroed state/context between fixtures and paths; normal model resets occurred at the real endpoints. Recorded a float32 byte-stream hash at the engine boundary and asserted it matched the app PCM16 decode (`int16 / 32768`) for every replay. Same model I/O adapter for both: 512 samples/32 ms plus preceding 64 samples, recurrent `state → stateN`, scalar 16 kHz sample rate, CPU EP with one intra-/inter-op thread.
- **Self:** onset `0.30`, continuation `0.20`, one frame to commit, 500 ms pre-roll, nominal 500 ms hangover (16 frames = 512 ms with the app's enabled fixed fast-translation policy). **Peer:** onset `0.40`, continuation `0.30`, three consecutive onset frames (96 ms) to commit, 500 ms pre-roll, and external delivery boundaries. Under age 4 s the Smart-off branch seals at the nominal 500 ms acoustic pause (512 ms on this grid). For Smart-on, production English policy probes at 224 ms; only a timely score below `0.75` delays the 512 ms seal to 800 ms. With a score at or above `0.75` or unavailable/late inference the earlier seal applies. Both Peer profiles use acoustic-only age steps: from 4 s, pause ≥192 ms; from 5 s, pause ≥128 ms for the local-provider policy exercised here (≥192 ms for cloud-final); hard cut at 6 s local/10 s cloud-final using the production rollover path. These later policies are code facts; the experiment exercised the 4 s step, not hard-cut or cloud-final behavior.
- Peer-on used English and a prewarmed production Smart Turn owner, model and feature builder. Peer-off selected the production `unsupported_language` decision with a manual `eo` fixture configuration, keeping the input PCM identical. This controls the branch, not a user-facing toggle or a working Esperanto ASR route. The sample clock was controlled and held at each probe frontier while real CPU inference finished, so the comparison deliberately exercises timely decisions, not real-time scheduling, startup, late/failure fallback, wall-clock latency, or throughput. Both on-vs-off paths kept the capture source and sink local; no app host, user settings/credentials, telemetry, devices, ASR/translation, displays, GPU, or personal recordings were used. No claim about capture hardware or downstream captions.

## Results — fixed ORT 1.28.0

16 clips, 57.760 s of audio including padding, 13 labeled intended turns and four non-speech controls. Speech bounds come from known placement of trimmed Flite PCM parts, not phoneme alignment. `yes-quiet36/48/54` are the same generated word scaled to the named negative **peak** dBFS; `soft-stop` fades the second half of `Please stop` by up to 36 dB; `soft-tail-word` appends a `Stop` at −37 dBFS after 64 ms; the three `pause-*` cases label the two parts as one turn. `separate-turns` labels two turns across 1,280 ms, and `old-pause` keeps the delayed continuation in the same annotated turn. The tone and impulse cases are synthetic stressors, not approximations of population false-positive rates.

| Path | Committed starts A → B | Missed intended turns A → B | Split intended turns A → B | False starts A → B |
| --- | ---: | ---: | ---: | ---: |
| Self | 16 → 16 | 1 → 0 | 2 → 2 | 2 → 1 |
| Peer Smart off | 16 → 17 | 1 → 0 | 3 → 3 | 1 → 1 |
| Peer Smart on | 14 → 15 | 1 → 0 | 1 → 1 | 1 → 1 |

A missed turn had no overlap with an emitted segment's core (`onset..seal`, exclusive of pre-roll). A split had two or more such segments; a false start had no such overlap with any labeled part (all observed examples were in dedicated negative clips). Separately, the union of emitted payload intervals (`pre-roll start..seal`) covered all labeled PCM for every detected turn; A omitted exactly 8,547 samples (534.188 ms), all from `yes-quiet54`, in each path. B omitted none. No annotated turns merged; no segment relied on EOF to close. These are VAD/delivery observations, not recognition of the words.

In the table, entries are `first accepted frame start / emitted start (commit) / emitted end (seal)` in ms from clip start, not audio arriving at a recognizer. `*` is a Peer Smart Turn incomplete decision at seal. Repeated label `1` marks parts of the same intended turn. Printed ground-truth times are rounded to 0.001 ms; the runner records exact sample coordinates.

| Clip | Labeled speech (turn:start–end, ms) | Self A | Self B | Peer off A | Peer off B | Peer on A | Peer on B |
| --- | --- | --- | --- | --- | --- | --- | --- |
| no-slt | 1:640–1011.562 | 640/672/1568 | 640/672/1536 | 640/736/1568 | 640/736/1536 | 640/736/1856* | 640/736/1824* |
| go-kal | 1:640–1156.125 | 640/672/1696 | 832/864/1696 | 640/736/1696 | 832/928/1696 | 640/736/1984* | 832/928/1984* |
| yes-quiet36 | 1:640–1174.188 | 672/704/1760 | 672/704/1728 | 704/800/1728 | 672/768/1728 | 704/800/1728 | 672/768/1728 |
| yes-quiet48 | 1:640–1174.188 | 928/960/1792 | 736/768/1696 | 960/1056/1760 | 768/864/1696 | 960/1056/2048* | 768/864/1696 |
| yes-quiet54 | 1:640–1174.188 | — | 768/800/1728 | — | 896/992/1728 | — | 896/992/2016* |
| soft-stop | 1:640–1415.562 | 640/672/1920 | 672/704/1888 | 640/736/1920 | 672/768/1888 | 640/736/1920 | 672/768/1888 |
| soft-tail-word | 1:640–1152.938, 1:1216.938–1735.188 | 640/672/2240 | 672/704/2240 | 672/768/2240 | 672/768/2240 | 672/768/2240 | 672/768/2240 |
| separate-turns | 1:640–1156.125, 2:2436.125–2807.688 | 640/672/1696, 2432/2464/3360 | 832/864/1696, 2432/2464/3328 | 640/736/1696, 2432/2528/3360 | 832/928/1696, 2432/2528/3328 | 640/736/1984*, 2432/2528/3648* | 832/928/1984*, 2432/2528/3616* |
| silence | — | — | — | — | — | — | — |
| white | — | — | — | — | — | — | — |
| impulses | — | 768/800/1440 | — | — | — | — | — |
| notes | — | 672/704/2208 | 672/704/2208 | 672/768/2176 | 672/768/2176 | 672/768/2464* | 672/768/2464* |
| pause-256 | 1:640–1424.75, 1:1680.75–2367.25 | 640/672/2912 | 672/704/2912 | 672/768/2912 | 672/768/2912 | 672/768/3200* | 672/768/3200* |
| pause-576 | 1:640–1424.75, 1:2000.75–2687.25 | 640/672/1984, 2016/2048/3232 | 672/704/1984, 1984/2016/3200 | 672/768/1984, 2016/2112/3232 | 672/768/1984, 2016/2112/3200 | 672/768/3520* | 672/768/3520* |
| pause-704 | 1:640–1424.75, 1:2128.75–2815.25 | 640/672/1984, 2144/2176/3360 | 672/704/1984, 2112/2144/3328 | 672/768/1984, 2144/2240/3360 | 672/768/1984, 2112/2208/3328 | 672/768/3648* | 672/768/3648* |
| old-pause | 1:640–1424.75, 1:1488.75–2273.5, 1:2337.5–3122.25, 1:3186.25–3971, 1:4035–4819.75, 1:5139.75–5826.25 | 640/672/6368 | 672/704/6368 | 672/768/5056, 5152/5248/6400 | 672/768/5056, 5152/5248/6336 | 672/768/5056, 5152/5248/6400 | 672/768/5056, 5152/5248/6336 |


### What changed the endpoint

- **Onset:** `No` kept its commit time. `Go` went from 32 to 224 ms after its labeled onset in Self, and from 96 to 288 ms in Peer; the repeated `Go` in `separate-turns` saw the same shift, not an independent voice/input. Peer still sent the whole word via pre-roll. For `yes-quiet48`, the candidate committed 192 ms earlier in each path. For `yes-quiet54`, A never committed (peak score 0.2883); B did, 160 ms after label onset in Self and 352 ms in Peer, still with whole-word payload due to pre-roll.
- **End:** on paired true segments (exclude the one new detection and both tone/transient controls), median B−A seal shift was −16 ms in Self (`n=14`), 0 ms in Peer off (`n=15`), and 0 ms in Peer on (`n=13`). The inferred acoustic end (`seal − reported trailing silence`) had the same medians; `yes-quiet48` is where the separation mattered. In Peer-on the inferred end was 1,248 → 1,184 ms, but total seal was 2,048 → 1,696 ms (352 ms earlier): Silero moved the probe context/frontier, and unchanged Smart Turn scored 0.09578 → 0.85958, switching from the 800 ms to 512 ms pause. The faded `soft-stop` acoustic end was 1,408 → 1,376 ms against the labeled end at 1,415.5625 ms; hangover kept the full tail in both. The separate soft-tail word retained its full payload and identical end in both.
- **Pause policy:** at 256 ms both models kept one segment in all paths; B skipped the intermediate Smart probe that A attempted, with no change in final seal. At 576 and 704 ms both models split in Self/Peer-off; timely incomplete Smart Turn kept each as one Peer segment for both. At the `old-pause` both Peer branches split at the 4-second acoustic age step (seal 5,056 ms); Smart Turn didn't override that path. The two intentionally separate turns were delivered as two in every path. Each model delivered 17 successful, timely Smart completions across the enabled fixture set.
- **False starts:** A's Self transient false start covered 768–1,440 ms before accounting for pre-roll; B did not commit. The transient exceeded A's onset threshold but failed the three-frame Peer rule, and neither Peer variant committed. Silence and white noise stayed closed in every path. The modulated tones falsely committed in all six paths; Smart Turn did not fix admission and extended the active false segment to 2,464 ms vs 2,176 ms with Peer Smart off.

### Bounded ORT cross-check — v6.3 held fixed

A separate environment changed only the ORT wheel to `1.32.0`; repeated the 48 B replays (same fixture fingerprint, CPU, app weights and configuration). Self and Peer-off each had 1,805 exactly equal Silero frame scores and identical segments; Peer-on timings matched except the `yes-quiet54` seal. At its unchanged 1,440 ms probe frontier, Smart Turn moved from **0.5490754843 to 0.8642676473**, across `0.75`; acoustic end remained at 1,216 ms, but the seal moved **2,016 → 1,728 ms**, losing the incomplete flag. The largest observed Smart score delta was 0.33618 (`No`: 0.61601 → 0.27983 at the same 1,248 ms probe, both incomplete). Any later Silero score changes in `yes-quiet54` follow the earlier gate reset, not a demonstrated v6.3 score change at fixed recurrent state.

A focused rerun on `no-slt`, `yes-quiet54` and `pause-704` fingerprinted **four** actual Smart Turn PCM/feature pairs across both environments, and reran each feature tensor twice through a fresh CPU session with the production Smart Turn options. Direct results were exactly equal to the corresponding owner-reported score, while the PCM and feature SHA-256 were equal across ORTs. For `yes-quiet54`, float audio SHA-256 `db5e3a3d23d02875a547746271c6507bf13dbcf3b74ca663cd8f07e66475a5a5`; float log-mel tensor SHA-256 `19477665e3e2d14fa3cd8d8d3d834c73af0059f2411bb59836010d96a15ab754`. This isolates a Runtime-version-dependent result on a fixed Smart Turn input in this environment; it does not identify the responsible operator, establish which score is more correct, or qualify the DLL for other [native-runtime consumers](native-runtime.md#nat-ort-py--nat-sherpa--defer-separate-dll-and-japanese-asr-changes).

## Integration decision and evidence limits

The narrow evidence is strong for the specific fixtures, production state machine, and CPU wheels; it is not a real-speech accuracy, microphone/loopback, recognizer, caption, build, or installed-runtime result. Before a separately authorized adoption, compare actual short-word and onset/end behavior on frozen natural speech with fixed ORT/thresholds, then use the [installed speech verification boundary](../../docs/verification.md#speech-recognition-and-translation) with owned synthetic replay into Self and Peer to verify capture→recognition delivery and exact packaged resource identity. Include soft-tail retention, false activations and quiet recovery, and a case where a later start is visible rather than hidden by checking only eventual recognition. If chosen, update the bundled asset, model identity/hash and corresponding notices/evidence together; keep the existing thresholds unless independently calibrated. Qualify any independent ORT change against the unchanged Smart Turn model and frozen input tensors, plus its other consumers. No model, dependency, settings or stock file was changed by this experiment.

## Reproduce

From the recorded checkout with Windows x64 CPython 3.14.10, uv 0.13.6, and **FFmpeg 8.0.1 `full_build-www.gyan.dev`** with `libflite` on `PATH` (observed `ffmpeg.exe` SHA-256 `74db6c184a03dba2bdfe23e1a1f41cf5a8385bc1de6a7a1b26db1dc541abef93`), use Bash. Early scratch setup hit Windows path newline handling and missing diagnostic import dependencies; the setup below uses an explicit no-newline scratch path and the complete import set that executed the runs. No product settings or processes are involved; install/download activity stays within scratch and public package/model URLs. Remove your scratch directory when finished.

```bash
scratch=$(python -B -c 'import tempfile; print(tempfile.mkdtemp(prefix="puri542-silero-").replace(chr(92),"/"),end="")')
for ort in 1.28.0 1.32.0; do
    uv venv --no-project --offline --python "$(command -v python)" "$scratch/$ort"
    uv --no-cache pip install --python "$scratch/$ort/Scripts/python.exe" \
        onnxruntime=="$ort" numpy==2.5.1 flatbuffers==25.12.19 packaging==26.3 \
        protobuf==6.33.6 scipy==1.18.0 soxr==1.1.0 janus==2.0.0 \
        httpx==0.28.1 httpcore==1.0.9 anyio==4.14.2 certifi==2026.10.23 idna==3.20 \
        h11==0.16.0 requests==2.34.2 urllib3==2.8.0 charset-normalizer==3.4.4
done
curl -fSsL https://raw.githubusercontent.com/snakers4/silero-vad/63d4a2a7bfce8cd9bb39ed8fa0afcb5236d73e01/src/silero_vad/data/silero_vad.onnx \
    -o "$scratch/silero-6.3.onnx"
for spec in replay:silero_edge.py focus:cross_focus.py; do
    block=${spec%%:*}
    awk -v b="$block" '$0=="<!-- " b " begin -->"{p=1;next} $0=="<!-- " b " end -->"{p=0} p&&!/^~~~/' \
        audits/issue-542/experiment-silero.md > "$scratch/${spec#*:}"
done
PYTHONPATH=src "$scratch/1.28.0/Scripts/python.exe" -B "$scratch/silero_edge.py" "$scratch/silero-6.3.onnx" > "$scratch/base.json"
PYTHONPATH=src "$scratch/1.32.0/Scripts/python.exe" -B "$scratch/silero_edge.py" "$scratch/silero-6.3.onnx" B > "$scratch/cross.json"
for ort in 1.28.0 1.32.0; do
    PYTHONPATH=src "$scratch/$ort/Scripts/python.exe" -B "$scratch/cross_focus.py" "$scratch/silero-6.3.onnx" > "$scratch/$ort.focus.txt"
done
```

The expected fixture fingerprint is `fd6587dc6174f522f50cba5068f96da034355c093fbdad0049f58703fb117b3d` (SHA-256 of sorted compact JSON containing each clip's raw PCM hash, exact truth sample coordinates, and length). The JSON output also stores all observed probabilities, segment events with sample coordinates, and Smart probe frontiers/scores. Frame onset/commit/seal samples convert to ms by division by 16; the `trailing_ms` value is already in milliseconds. The fixture is independent of model choice; do not compare runs with different fingerprints.

<details>
<summary>Production-path replay and fixture generator</summary>

<!-- replay begin -->
~~~python
import asyncio
import hashlib
import json
import subprocess
import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnxruntime as ort

from puripuly_heart.app.adapters.peer_capture.peer_capture_vad import PeerCaptureVadAdapter
from puripuly_heart.app.adapters.self_capture.self_capture_vad import SelfCaptureVadAdapter
from puripuly_heart.config import runtime_resolution as config
from puripuly_heart.core.audio.format import AudioCaptureSpan, AudioFrameF32, pcm16le_bytes_to_float32
from puripuly_heart.core.audio.ownership import AudioSegmentSettingsSnapshot, PeerAudioSegmentLedger
from puripuly_heart.core.audio.smart_turn import SmartTurnInferenceOwner, smart_turn_language_profile
from puripuly_heart.core.runtime import audio_vad_loop
from puripuly_heart.core.vad.gating import SpeechEnd, SpeechStart, VadGating, create_peer_vad_gating
from puripuly_heart.core.vad.silero import SileroVadOnnx

SR, CHUNK = config.STT_DEFAULT_SAMPLE_RATE_HZ, 512
ROOT = Path(audio_vad_loop.__file__).resolve().parents[2]
FILES = {
    'A': (ROOT / 'data/vad/silero_vad.onnx', '1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3'),
    'B': (Path(sys.argv[1]), 'f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31'),
    'S': (ROOT / 'data/models/smart-turn-v3.2-cpu.onnx', '2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f'),
}


def sha(x):
    return hashlib.sha256(x).hexdigest()


def zeros(ms):
    return np.zeros(ms * 16, np.float64)


@cache
def spoken(text, voice='slt', peak_db=-9, end_db=0):
    raw = subprocess.check_output([
        'ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error', '-f', 'lavfi',
        '-i', f'flite=text={text}:voice={voice}', '-ar', '16000', '-ac', '1',
        '-c:a', 'pcm_s16le', '-f', 's16le', 'pipe:1',
    ])
    x = np.frombuffer(raw, dtype='<i2').astype(np.float64)
    peak = np.max(np.abs(x))
    good = np.flatnonzero(np.abs(x) >= max(32, peak * 10**(-42/20)))
    x = x[good[0]:good[-1]+1] * (32767 * 10**(peak_db/20) / peak)
    if end_db:
        x *= 10**(np.clip((np.arange(x.size) / (x.size - 1) - .5) * 2, 0, 1) * end_db / 20)
    return x


def fixtures():
    rng = np.random.Generator(np.random.PCG64(542))
    t = np.arange(SR, dtype=np.float64) / SR
    white = rng.integers(-3276, 3277, SR).astype(np.float64)
    impulses = sum(10000 * np.exp(-100 * np.maximum(0, t - at)) * (t >= at)
                   * np.sin(2*np.pi*770*(t-at)) for at in (.13, .28, .33, .47, .61, .88))
    notes = (2800*np.sin(2*np.pi*220*t) + 1500*np.sin(2*np.pi*330*t)) * np.sin(2*np.pi*1.5*t)**2
    rows = [
        ('no-slt', [('1', spoken('No'))]),
        ('go-kal', [('1', spoken('Go', 'kal16'))]),
        ('yes-quiet36', [('1', spoken('Yes', 'rms', -36))]),
        ('yes-quiet48', [('1', spoken('Yes', 'rms', -48))]),
        ('yes-quiet54', [('1', spoken('Yes', 'rms', -54))]),
        ('soft-stop', [('1', spoken('Please stop', end_db=-36))]),
        ('soft-tail-word', [('1', spoken('I said')), ('', zeros(64)), ('1', spoken('Stop', peak_db=-37))]),
        ('separate-turns', [('1', spoken('Go', 'kal16')), ('', zeros(1280)), ('2', spoken('No'))]),
        ('silence', [('', zeros(1000))]),
        ('white', [('', white)]),
        ('impulses', [('', impulses)]),
        ('notes', [('', notes)]),
    ]
    for gap in (256, 576, 704):
        rows.append((f'pause-{gap}', [('1', spoken('I thought that')), ('', zeros(gap)),
                                      ('1', spoken('we could leave'))]))
    rows.append(('old-pause', [('1', spoken('I thought that')), ('', zeros(64))] * 5
                 + [('', zeros(256)), ('1', spoken('we could leave'))]))
    out = {}
    for name, parts in rows:
        x, truth, cursor = [zeros(640)], [], 10240
        for label, data in parts:
            if label:
                truth.append([label, cursor, cursor+data.size])
            x.append(data)
            cursor += data.size
        x.append(zeros(1600))
        x.append(np.zeros((-(cursor + 25600)) % CHUNK))
        out[name] = (np.rint(np.concatenate(x)).astype('<i2').tobytes(), truth)
    return out


class TraceSmart(SmartTurnInferenceOwner):
    def submit(self, identity, audio, completion):
        async def observed(result):
            self.results.append([identity.source_frontier, result.outcome, result.score,
                                 result.completed_at_monotonic_s < identity.complete_deadline_monotonic_s])
            await completion(result)
        return super().submit(identity, audio, observed)


async def replay(raw, path, profile):
    peer = profile != 'self'
    samples = pcm16le_bytes_to_float32(raw)
    pos = 0
    clock = lambda: pos / SR
    cfg = SimpleNamespace(target_sample_rate_hz=SR,
        ring_buffer_ms=config.STT_DEFAULT_RING_BUFFER_MS,
        vad_pre_roll_ms=config.PEER_STT_DEFAULT_VAD_PRE_ROLL_MS,
        vad_speech_threshold=(config.PEER_STT_DEFAULT_VAD_SPEECH_THRESHOLD if peer
                              else config.STT_DEFAULT_VAD_SPEECH_THRESHOLD),
        vad_hangover_ms=(config.PEER_STT_DEFAULT_VAD_HANGOVER_MS if peer
                         else config.STT_DEFAULT_VAD_HANGOVER_MS))
    adapter = (PeerCaptureVadAdapter(lambda: path, SileroVadOnnx, create_peer_vad_gating)
               if peer else SelfCaptureVadAdapter(lambda: path, SileroVadOnnx, VadGating))
    vad = adapter(cfg)
    vad.reset()
    engine = vad.engine
    hashes, scores, segments = hashlib.sha256(), [], []
    class EngineTap:
        def speech_probability(self, chunk, *, sample_rate_hz):
            hashes.update(chunk.tobytes())
            return engine.speech_probability(chunk, sample_rate_hz=sample_rate_hz)
        def reset(self):
            engine.reset()
    vad.engine = EngineTap()
    smart, ledger = None, None
    if peer:
        language = 'en' if profile == 'peer-on' else 'eo'
        effective, threshold = smart_turn_language_profile('manual', language)
        assert (effective == 'on') == (profile == 'peer-on')
        if effective == 'on':
            smart = TraceSmart(model_path=FILES['S'][0], clock=clock)
            smart.results = []
            smart.request_prepare()
            async with asyncio.timeout(4):
                while smart.snapshot.availability == 'loading':
                    await asyncio.sleep(.001)
            assert smart.snapshot.availability == 'ready'
        ledger = PeerAudioSegmentLedger(activation_generation=1, settings=AudioSegmentSettingsSnapshot(
            provider_id=config.STT_PROVIDER_LOCAL_GRANITE, provider_signature=(), runtime_signature=(),
            source_mode='manual', source_language=language, expected_languages=(language,),
            target_sample_rate_hz=SR, vad_speech_threshold=cfg.vad_speech_threshold,
            vad_hangover_ms=cfg.vad_hangover_ms, vad_pre_roll_ms=cfg.vad_pre_roll_ms,
            vad_exit_threshold=vad.continuation_threshold, delivery_profile_effective=effective,
            delivery_availability='ready' if smart else 'disabled', delivery_threshold=threshold))

    class Source:
        async def frames(self):
            nonlocal pos
            for a in range(0, samples.size, CHUNK):
                pos = a + CHUNK
                yield AudioFrameF32(samples[a:pos], SR, capture=AudioCaptureSpan(0, a//CHUNK, SR, a, pos, a/SR, pos/SR))
                if smart and smart.snapshot.active_request is not None:
                    async with asyncio.timeout(4):
                        while smart.snapshot.active_request is not None:
                            await asyncio.sleep(.001)

    class Sink:
        async def observe_source_activity(self, **kwargs):
            scores.append(vad.last_probability)
        async def handle_owned_vad_event(self, owned):
            await self.handle_vad_event(owned.event, owned.segment.smart_turn_incomplete)
        async def handle_vad_event(self, event, incomplete=False):
            if isinstance(event, SpeechStart):
                onset = event.chunk_capture[0].normalized_start_sample
                segments.append(dict(onset=onset, commit=pos, payload=onset-len(event.pre_roll),
                                     genuine=event.genuine_onset))
            if isinstance(event, SpeechEnd):
                segments[-1].update(seal=pos, trailing_ms=event.trailing_silence_ms,
                                    reason=event.reason, incomplete=incomplete)
    try:
        await audio_vad_loop.run_audio_vad_loop(source=Source(), vad=vad, sink=Sink(),
            target_sample_rate_hz=SR, channel_label='peer' if peer else 'self', segment_ledger=ledger,
            monotonic_clock=clock, smart_turn_owner=smart)
        assert hashes.hexdigest() == sha(samples.tobytes()) and len(scores) == samples.size//CHUNK
        assert all(seg['reason'] != 'source_eof' for seg in segments)
        if smart:
            assert not smart.snapshot.late_count and not smart.snapshot.busy_skip_count
            assert len(smart.results) == smart.snapshot.inference_count
            assert all(row[1] == 'complete' and row[3] for row in smart.results)
        return dict(segments=segments, scores=scores, probes=smart.results if smart else [])
    finally:
        if smart:
            await smart.close()


async def main():
    for path, wanted in FILES.values():
        assert sha(path.read_bytes()) == wanted, path
    compiled = fixtures()
    manifest = {name: dict(sha=sha(raw), truth=truth, samples=len(raw)//2) for name,(raw,truth) in compiled.items()}
    fingerprint = sha(json.dumps(manifest, sort_keys=True, separators=(',',':')).encode('ascii'))
    print(f'ORT {ort.__version__}, NumPy {np.__version__}, manifest {fingerprint}', file=sys.stderr)
    out = dict(ort=ort.__version__, fingerprint=fingerprint, fixtures=manifest, runs={})
    for model in sys.argv[2] if len(sys.argv) > 2 else 'AB':
        out['runs'][model] = {}
        for mode in ('self','peer-off','peer-on'):
            out['runs'][model][mode] = {}
            for name, (raw, truth) in compiled.items():
                out['runs'][model][mode][name] = await replay(raw, FILES[model][0], mode)
    print(json.dumps(out, separators=(',',':')))


if __name__ == '__main__':
    asyncio.run(main())
~~~
<!-- replay end -->

</details>

<details>
<summary>Focused same-tensor Smart Turn diagnostic</summary>

<!-- focus begin -->
~~~python
import asyncio
import json

import silero_edge as h
from puripuly_heart.core.audio.smart_turn import prepare_smart_turn_audio
from puripuly_heart.core.audio.smart_turn_features import compute_whisper_log_mel_features


class Fingerprinted(h.TraceSmart):
    def submit(self, identity, audio, completion):
        audio_sha = h.sha(audio.tobytes())
        features = compute_whisper_log_mel_features(prepare_smart_turn_audio(audio, sample_rate_hz=h.SR))
        features_sha = h.sha(features.tobytes())
        async def observed(result):
            assert audio_sha == h.sha(audio.tobytes())
            verifier = h.ort.InferenceSession(str(h.FILES['S'][0]), providers=['CPUExecutionProvider'], sess_options=options)
            value = float(verifier.run(None, {'input_features': features[None]})[0].flat[0])
            assert value == result.score
            assert result.score == float(verifier.run(None, {'input_features': features[None]})[0].flat[0])
            self.results[-1].extend([audio_sha, features_sha])
            await completion(result)
        return super().submit(identity, audio, observed)


options = h.ort.SessionOptions()
options.execution_mode = h.ort.ExecutionMode.ORT_SEQUENTIAL
options.inter_op_num_threads = 1
options.intra_op_num_threads = 2
options.add_session_config_entry('session.force_spinning_stop', '1')
options.graph_optimization_level = h.ort.GraphOptimizationLevel.ORT_ENABLE_ALL
h.TraceSmart = Fingerprinted


async def main():
    rows = h.fixtures()
    for name in ('no-slt', 'yes-quiet54', 'pause-704'):
        result = await h.replay(rows[name][0], h.FILES['B'][0], 'peer-on')
        assert all(len(probe) == 6 for probe in result['probes'])
        print(name, json.dumps([result['segments'], result['probes']], separators=(',',':')))


asyncio.run(main())
~~~
<!-- focus end -->

</details>
