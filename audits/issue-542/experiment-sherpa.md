# #542 — Windows Japanese Parakeet / Sherpa × ONNX Runtime experiment

**Decision: keep the Sherpa 1.13.8 pair; advance canonical ONNX Runtime 1.32.0 to a separate owner decision.** Sherpa 2.0.3 bound both tested ONNX Runtime DLLs and returned identical text, but showed no clear benefit at fixed ORT. ORT 1.32.0 made this short Japanese ASR path consistently faster at both fixed Sherpa versions. It did not need a Sherpa upgrade. Do not adopt either change from this probe alone: ORT also serves other owners; qualify their workloads and a new Windows installer. This updates the evidence for [NAT-SHERPA and NAT-ORT-PY](native-runtime.md#nat-ort-py--nat-sherpa--defer-separate-dll-and-japanese-asr-changes), not the product pins.

## Design and inputs

- Product source `0c3c558c4cf235d58c33680846f1c4fc6df572cc`; report revision `3229e8cb0d709d8a6f1864979116c932142ba7e9`. The source, ASR benchmark inputs/scorer, build scripts, manifest and lock used in this probe are unchanged between those revisions. Windows x64 build 26300, CPython 3.14.10, uv 0.13.6, Ryzen 7 9800X3D (8C/16T). Same CPU, locked supporting packages and production two-thread greedy CTC in all cells.
- Actual production `create_local_cpu_backend(..., source_language="ja")` → asset validation → `ensure_local_sherpa_windows_runtime()` → Sherpa recognizer → `open_session`/`send_audio_f32`/`on_speech_end` → final text. The main runs used the source bootstrap (which first imports Python ORT to find CAPI). Follow-up runs used the same frozen source with the native-layout branch, per-cell pruned `site-packages` and optionally Python ORT already active through the real bundled Silero consumer.
- Eight fresh, serial source processes in order `BB CB BC CC CC BC CB BB`. Each opened three successive sessions on one backend, decoded both clips in each session, drained its event iterator through close, and closed the backend. Each subprocess used `-I -B -S`, a separate working directory/profile/temp/app data, a system-only initial DLL `PATH`, and an isolated cell package root. The production module origins and package metadata versions were checked. No application host, provider credentials, external service, capture device, or output was started. Checked both actual text and the live DLL binding: a nonempty final by itself cannot show which ORT backed it.
- Fixed model `parakeet-tdt-ctc-0.6b-ja-int8-sherpa`, [model source at `bef18eb066808c90bd0f5df5be685767b0732de8`](https://huggingface.co/csukuangfj/sherpa-onnx-nemo-parakeet-tdt_ctc-0.6b-ja-35000-int8/tree/bef18eb066808c90bd0f5df5be685767b0732de8). Copied the installed model and its manifest to scratch, read-only as input to all cells; both hashes matched the [product manifest](../../src/puripuly_heart/data/models/parakeet-tdt-ctc-0.6b-ja-int8-sherpa.manifest.json): `model.int8.onnx`, 655,542,604 B, SHA-256 `3addd00ef5bd1742078389e540b77394e4a508bdf2f4c9ad1b4a76d93e76598e`; `tokens.txt`, 28,557 B, `732f64c53909f2620c713f4106b487d92e6f54a6915b3cd3d1dbd32f9f4f392a`.
- Two already-prepared, clean natural speech clips, neither selected from a recognition result. Frozen references: [`benchmarks/asr/inputs/ja.jsonl`](../../benchmarks/asr/inputs/ja.jsonl), Git blob `4a5b2b87b8e8fe2aa2d3c510f3504869c291b891`. [IngCrowd Inc. / 株式会社イングクラウド, Japanese Themed Casual Conversation, `e2eed8769400269f20821deb0e47e68b40012e8b`](https://huggingface.co/datasets/IngCrowd/japanese-themed-dialogue/tree/e2eed8769400269f20821deb0e47e68b40012e8b), CC-BY-NC-4.0; local noncommercial research only. No audio or private paths in this report. Both are mono PCM16 at 16 kHz, converted once to little-endian float32 by dividing by 32768, without resampling.

| Clip ID, duration | WAV SHA-256 | Inference PCM float32 SHA-256 |
| --- | --- | --- |
| `ja-ingcrowd-10-speaker_2-a311`, 3.625 s / 58,000 samples | `c44bdb688b29f3f53a8ad73aa7b694159c642277b9c00c4cbc50e0f290a5ba6c` | `234120180c61e91874a40a1fb4ed04bb5f397be50523bc571d7330c2df3fcfc5` |
| `ja-ingcrowd-01-speaker_2-a42`, 2.780 s / 44,480 samples | `79a778c6d977be4eb94431abd4a5f7104ad19f65871f086b860bd07712068007` | `63370ef86175d7bfb867d3ea352f1561ba8ce862b0dc250e556d79787e7cad31` |

## Runtime results

All eight source children exited 0 after twelve finals per cell, 48 total; all four native-layout children also exited 0 and returned two finals each. The source and native results were **byte-identical as text** across versions, repeat sessions and fresh processes. The reference comparison uses the existing Japanese [benchmark scorer](../../benchmarks/asr/score.py): NFKC, casefold, filter to letters/numbers/marks, then character edit distance. The mismatches on `a42` are present on baseline too, not a candidate regression.

| Input | Annotated reference | Actual final in every cell | Edits |
| --- | --- | --- | --- |
| `a311` | 先に友達を作っちゃえばいいかも。その、言語を話す。 | 先に友達を作っちゃえばいいかもその言語を話す | 0/22 |
| `a42` | いやー普通になんか実家帰って | いや普通に何か実家帰って | 3/14 |

### Timings, Windows CPU component only

`First open` is immediately before `await backend.open_session()` to return (asset readiness validation, bootstrap/imports, native model/session construction; **not** process launch). Two fresh processes per cell, OS cache uncontrolled. `Resident` is immediately before PCM submission to receipt of the final in sessions 2–3 on the still-loaded backend; four samples per clip/cell. Values below are milliseconds, with a median and range for resident measurements. They exclude pacing, VAD segmentation, translation, output delivery, and presentation.

| Cell: Sherpa pair × canonical ORT | First open (two observations) | Resident `a311` median [range] | Resident `a42` median [range] |
| --- | ---: | ---: | ---: |
| BB: 1.13.8 × 1.28.0 | 2,383 / 1,732 | 158 [126–223] | 135 [101–166] |
| CB: 2.0.3 × 1.28.0 | 2,040 / 1,615 | 152 [138–173] | 117 [101–144] |
| BC: 1.13.8 × 1.32.0 | 1,092 / 870 | 105 [101–113] | 86 [82–89] |
| CC: 2.0.3 × 1.32.0 | 942 / 928 | 103 [99–110] | 85 [83–99] |

At fixed Sherpa, both forward and reverse passes favor ORT 1.32.0 for first open, and its timings are also lower for both short clips. At fixed ORT, Sherpa's timings overlap and it did not change either final. The native-layout Silero-first follow-up gives the same first-open direction: 1,583 / 1,618 ms on ORT 1.28.0 and 919 / 870 ms on 1.32.0 (baseline/candidate Sherpa, one observation each). Strong enough to justify reviewing ORT independently, not an application-wide speedup, corpus accuracy claim, or tail-latency estimate. No other CPUs, provider devices, long audio, or cache conditions were qualified.

### Binding, failure and recovery

- Every successful ASR process mapped **one** `onnxruntime.dll`, from its own `site-packages/onnxruntime/capi`. `GetModuleFileNameW` identified the mapped `HMODULE`; `OrtGetApiBase()->GetVersionString()` returned the expected `1.28.0` or `1.32.0`. Both Sherpa `.pyd` files import ORT ordinal 1 (statically `OrtGetApiBase` in both canonical DLLs). The mapped `.pyd`'s live import address table slot equalled `GetProcAddress` for that export in the canonical module. No preload was added by the probe. This confirms binding, not which API level Sherpa requested from the table.
- Source runs also mapped their own `onnxruntime_pybind11_state.pyd` and `onnxruntime_providers_shared.dll`. The initial native-layout runs resolved directly to CAPI and mapped only standalone ORT plus Sherpa (no Python ORT extension). In the Silero-first follow-up the actual bundled `SileroVadOnnx` CPU consumer evaluated the same 512-sample slice of `a311` (`[16000:16512]`) before and after Sherpa, with reset; `0.06882938742637634` both times in every cell. It first mapped just Python ORT extension/shared-provider DLL; Sherpa subsequently bound canonical standalone ORT. This is one same-process neighbor check, not VAD/replay qualification.
- Every positive process first tried an empty model root: `LocalSTTModelMissingError` (`local STT model directory is missing`), no recognizer or ORT/Sherpa mapping. Both candidate Sherpa native-layout cells were also started with a scratch CAPI directory missing its two required DLLs, while retaining the Sherpa wheel files. Both returned `LocalParakeetSherpaLoadError` caused by `LocalSherpaRuntimeBootstrapError`, identifying both DLLs; no mapping, no bundled fallback. Both succeeded against the intact stage in fresh processes. `uv pip install --dry-run` with each cross-version Sherpa binding/core pair rejected it (exit 1); both published binding wheels require their exact matching core. The two mixed **ORT/Sherpa** cells passed; deliberately forcing incoherent binding/core wheels is not a supported runtime combination.
- Initial scratch attempts were not compatibility failures: a pre-interjection public fixture did not reach ASR because the isolated target lacked `httpx`; the first prepared-clip attempt then lacked `requests`. Staged the needed supporting packages from the same frozen lock across all cells. The first repeat driver discarded its event generator after each final instead of draining on close. Its next session waited on the prior handoff, and six children reported empty repetition finals before the outer 120 s deadline. The repaired driver kept one iterator per session, drained it to end after close, and kept the original assertions for nonempty final, correct load, and restart. The complete corrected 8-process matrix is reported above; no product code or expectations changed.

## Wheel and release-staging evidence

Verified SHA-256 of downloaded win_amd64 wheels against PyPI, and against `uv.lock` for baseline wheels. PyPI JSON provides file URLs (see replay below).

| Exact wheel | SHA-256 |
| --- | --- |
| `sherpa_onnx-1.13.8-cp314-cp314-win_amd64.whl` | `1ced230bdd02f4d50106ce5c41e5f9142b45248e67ca532c84439d0475932bb8` |
| `sherpa_onnx_core-1.13.8-py3-none-win_amd64.whl` | `5579e80196d516e6dae23c8f629292ce3142ab8869925d32b94612fd86f93733` |
| `sherpa_onnx-2.0.3-cp314-cp314-win_amd64.whl` | `8fd88f9758ff544095a0eed8a991acbf8ae97b696afcd4de453d1db810c4c733` |
| `sherpa_onnx_core-2.0.3-py3-none-win_amd64.whl` | `798ba3803b6461bac9eca5a7f3927f04e7a54173155e3f0479e6abd89bb4bc59` |
| `onnxruntime-1.28.0-cp314-cp314-win_amd64.whl` | `f2a3b9e30ce880d4ca54999cb313569e36da4f62eefe25f87be18f43e9a3a4d5` |
| `onnxruntime-1.32.0-cp314-cp314-win_amd64.whl` | `2b08ee990d00ab2ee129c5e039f7339963335a4d76f5bd22bfb4f896ae1cec0a` |

| Native payload (relative to `site-packages`) | 1.28.0 ORT / 1.13.8 Sherpa SHA-256 | 1.32.0 ORT / 2.0.3 Sherpa SHA-256 |
| --- | --- | --- |
| `onnxruntime/capi/onnxruntime.dll` (actual binding by ORT column) | `6788050502eeb1317e359c84339a6b7d67635e96e231794f4e608c1c00aae058` | `f529520505e46ba357e8042bb690f30135b2df01f5ff674b8d069f8201e091e9` |
| `onnxruntime/capi/onnxruntime_providers_shared.dll` | `380f1b47bfbc7164742f9c6bedcd76f43768b1062968cc4bd9974f721bca6894` | `a3c19ef4c526f9d5f9275a6598ecac810189863c8503964ffaf2692c3be207c1` |
| `onnxruntime/capi/onnxruntime_pybind11_state.pyd` | `9e063f27008621d195aa034b428a7f27b7e9692cbc438a6e086bd55f553b072b` | `5a645357c5d8ea5a853b01a7dd7158d3b6b86bd9833f786868e63fe559f9f4ba` |
| `sherpa_onnx/lib/_sherpa_onnx.cp314-win_amd64.pyd` | `8741e0ca77536d65e6018e645789e5cbc2e187abf30dc5a304e1e47dffdd36b2` | `3b0763ed9e42456454209e6ff8f431ea117a57acfb155dbbd138245ece18b712` |
| `sherpa_onnx/lib/onnxruntime.dll` (retained but **unmapped**) | `7f66f939a881baf4f46a2216496798edf4a1429878b646d12674aa62f27d8a25` | Same bytes, PE `1.28.2` |

- [Actual release pruner](../../src/puripuly_heart/release_evidence/native_packaging_pruning.py) accepted BB unchanged. It correctly refused CB/CC on the qualified core version and BC on the qualified ORT version. Repeated on scratch with only `_QUALIFIED_WHEELS` version entries replaced in process, never in source. All cells removed the three identical RECORD-owned `Scripts` DLL copies and 1,108 scientific test files, rewrote the owning RECORDs, retained the three `sherpa_onnx/lib` originals and preserved both canonical CAPI DLLs. The obsolete `_runtime/local_qwen` copy was absent. Confirmed removed Sherpa paths absent and retained copies still RECORD-listed with the evidence digests. Native-layout decode succeeded in all four pruned roots.
- The retained C/C++ API DLLs change bytes in the candidate; PE inspection of the C API observed 173→185 named `SherpaOnnx*` exports with none removed. Export-name compatibility is not C/C++ ABI verification; neither DLL was mapped by this Python ASR path. Both Sherpa wheels retain the same license text, with no license member in either core wheel; ORT retains its license but changes `onnxruntime/ThirdPartyNotices.txt`. The candidate ORT wheel adds 3,029,892 B; this is not an installer size measurement.
- No native launcher, embedded Python/zip, release artifact, upgrade cleanup, full Self/Peer capture, GUI, live output, other audio types, or photo/Smart Turn workload was qualified here. For ORT selection, carry forward cross-owner photo and Python ORT checks and qualify signed installer packaging/upgrade and notices; keep the Sherpa pair at 1.13.8 unless an independent benefit is found. The experiment made no product, lock, GitHub or shared-user-data changes.

## Replay

Use a Windows x64 checkout at the pinned source or the report revision, standard CPython 3.14.10 and an existing local preparation of the benchmark `data` tree. Run from that checkout. Set `$prepared` to the checkout with the **read-only** prepared audio. Keep audio and the copied model in scratch, not the repository. Acquire the six wheels above from `https://pypi.org/pypi/<distribution>/<version>/json` (`urls[]` exact filename), checking `Get-FileHash -Algorithm SHA256`. Acquire the remaining wheel versions/hashes from `uv.lock`. Use a private wheelhouse and cache; `uv` then runs offline with no project sync or builds.

```powershell
$python = uv python find 3.14.10 --system
$repo = (Get-Location).Path
# Set $prepared to the checkout containing benchmarks/asr/data/ja.
$root = Join-Path ([IO.Path]::GetTempPath()) ("sherpa-542-" + [guid]::NewGuid().ToString('N'))
$wheelhouse = New-Item -ItemType Directory "$root/wheelhouse" -Force
$env:UV_CACHE_DIR = "$root/cache"
$model = 'parakeet-tdt-ctc-0.6b-ja-int8-sherpa'
New-Item -ItemType Directory "$root/models/$model" -Force | Out-Null
foreach ($name in 'model.int8.onnx','tokens.txt','installed-manifest.json') {
    Copy-Item -LiteralPath "$env:LOCALAPPDATA/puripuly-heart/models/$model/$name" "$root/models/$model/$name"
}
# Populate $wheelhouse now, with the SHA-verified wheel files described above.
$deps = ('numpy==2.5.1 scipy==1.18.0 flatbuffers==25.12.19 packaging==26.3 protobuf==6.33.6 ' +
  'httpx==0.28.1 httpx2==2.16.0 httpcore==1.0.9 httpcore2==2.16.0 httpx2-jsfetch==1.0 ' +
  'anyio==4.14.2 truststore==0.10.4 h11==0.16.0 idna==3.20 certifi==2026.10.23 ' +
  'requests==2.34.2 urllib3==2.8.0 PySocks==1.7.1 chardet==5.2.0 charset-normalizer==3.4.4 ' +
  'click==8.4.2 rich==15.0.0 pygments==2.21.0 markdown-it-py==4.2.0 mdurl==0.1.2 colorama==0.4.6').Split(' ')
foreach ($id in 'BB','CB','BC','CC') {
    $s = if ($id[0] -eq 'C') {'2.0.3'} else {'1.13.8'}
    $o = if ($id[1] -eq 'C') {'1.32.0'} else {'1.28.0'}
    uv --no-config pip install --python $python --offline --no-index --find-links $wheelhouse.FullName `
        --no-deps --only-binary :all: --link-mode copy --target "$root/$id/site-packages" @deps `
        "sherpa-onnx==$s" "sherpa-onnx-core==$s" "onnxruntime==$o"
    if ($LASTEXITCODE) { throw "Staging failed: $id" }
}
# Save the probe below as $root/probe.py. The driver always creates a fresh process per cell.
& $python -I -B -S "$root/probe.py" drive $repo $prepared $root source BB CB BC CC CC BC CB BB
```

```python
import asyncio, ctypes as c, ctypes.wintypes as w, hashlib, importlib.metadata
import json, os, struct, subprocess, sys, tempfile, time, wave
from pathlib import Path

def digest(p):
    with p.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

role, repo, prepared, root, mode, *cells = sys.argv[1:]
repo, prepared, root = map(lambda s: Path(s).resolve(), (repo, prepared, root))
if role == 'drive':
    for cell in cells:
        case = root / cell
        work = Path(tempfile.mkdtemp(dir=case))
        env = {k: os.environ[k] for k in ('SystemRoot','WINDIR','ComSpec','SystemDrive') if k in os.environ}
        env.update(PATH=str(Path(env['SystemRoot'])/'System32'), TEMP=str(work), TMP=str(work),
                   LOCALAPPDATA=str(work/'local'), APPDATA=str(work/'roaming'), USERPROFILE=str(work/'profile'))
        if mode != 'source':
            native = work/'empty-runtime' if mode == 'missing-dll' else case
            if mode == 'missing-dll':
                (native/'site-packages/onnxruntime/capi').mkdir(parents=True)
            env.update(PURIPULY_HEART_NATIVE_RESOURCE_ROOT=str(repo/'src'),
                       PURIPULY_HEART_NATIVE_RUNTIME_ROOT=str(native))
        subprocess.run([sys.executable, '-I', '-B', '-S', '-X', 'faulthandler', '-u', __file__,
                        'child', str(repo), str(prepared), str(root), mode, cell],
                       cwd=work, env=env, timeout=40, check=True)
    raise SystemExit(0)

cell, = cells
case = root/cell
sys.path[:0] = [str(repo/'src'), str(case/'site-packages'), str(repo/'benchmarks/asr')]
import numpy as np
from score import accuracy
from puripuly_heart.core.local_asr.local_sherpa_runtime import LocalSherpaRuntimeBootstrapError
from puripuly_heart.core.local_asr.local_stt_assets import (
    PARAKEET_JAPANESE_MODEL_ID, LocalSTTModelMissingError, LocalParakeetSherpaLoadError)
from puripuly_heart.providers.stt.local_cpu import create_local_cpu_backend
from puripuly_heart.runtime_layout import current_runtime_layout

k = c.WinDLL('kernel32')
def win(name, ret, *params):
    fn = getattr(k, name); fn.restype, fn.argtypes = ret, params; return fn
process = win('GetCurrentProcess', w.HANDLE)()
enum = win('K32EnumProcessModules', w.BOOL, w.HANDLE, c.POINTER(w.HMODULE), w.DWORD, c.POINTER(w.DWORD))
name = win('GetModuleFileNameW', w.DWORD, w.HMODULE, w.LPWSTR, w.DWORD)
export = win('GetProcAddress', c.c_void_p, w.HMODULE, c.c_char_p)

def mapped():
    entries, n = (w.HMODULE*1024)(), w.DWORD()
    assert enum(process, entries, c.sizeof(entries), c.byref(n)) and n.value < c.sizeof(entries)
    paths = {}
    for h in entries[:n.value//c.sizeof(w.HMODULE)]:
        path = c.create_unicode_buffer(32768); assert name(h, path, len(path))
        p = Path(path.value)
        if any(s in p.name.lower() for s in ('onnxruntime','sherpa_onnx','sherpa-onnx')):
            paths[p] = h
    return paths

def check_binding():
    paths = mapped()
    dll, = [p for p in paths if p.name.lower() == 'onnxruntime.dll']
    assert dll == case/'site-packages/onnxruntime/capi/onnxruntime.dll'
    address = export(paths[dll], b'OrtGetApiBase'); assert address
    api = c.WINFUNCTYPE(c.c_void_p)(address)()
    version = c.WINFUNCTYPE(c.c_char_p)((c.c_void_p*2).from_address(api)[1])().decode()
    assert version == ('1.32.0' if cell[-1] == 'C' else '1.28.0')
    pyd, = [h for p,h in paths.items() if p.name.startswith('_sherpa_onnx') and p.suffix=='.pyd']
    def read(fmt, addr): return struct.unpack(fmt, c.string_at(addr, struct.calcsize(fmt)))
    pe, = read('<I', pyd+60)
    imports, size = read('<II', pyd+pe+24+112+8)  # AMD64 PE32+ import directory
    for desc in range(pyd+imports, pyd+imports+size, 20):
        lookup, _, _, dllname, iat = read('<5I', desc)
        if not dllname: break
        if c.string_at(pyd+dllname).lower() != b'onnxruntime.dll': continue
        slot, = read('<Q', pyd+lookup)
        assert slot == (1<<63)|1 and read('<Q', pyd+iat) == (address,)
        print(cell, 'mapped / IAT matched', version, [(str(p.relative_to(case)), digest(p)) for p in paths])
        return
    raise AssertionError('No Sherpa import of onnxruntime.dll')

def backend(path):
    return create_local_cpu_backend(PARAKEET_JAPANESE_MODEL_ID, model_root=path,
                                    source_language='ja', sample_rate_hz=16000, stream_label='self')

async def run():
    assert not mapped()
    model_root = root/'models'
    empty = backend(current_runtime_layout().model_cache_root)
    try:
        await empty.open_session()
    except LocalSTTModelMissingError as e:
        print(cell, type(e).__name__, str(e)); assert not empty.is_loaded and not mapped()
    else:
        raise AssertionError('Missing model opened')
    finally:
        await empty.close()
    b = backend(model_root)
    if mode == 'missing-dll':
        try:
            await b.open_session()
        except LocalParakeetSherpaLoadError as e:
            assert isinstance(e.__cause__, LocalSherpaRuntimeBootstrapError)
            assert 'onnxruntime.dll' in str(e) and 'onnxruntime_providers_shared.dll' in str(e)
            assert not b.is_loaded and not mapped()
            print(cell, type(e).__name__, type(e.__cause__).__name__)
        else:
            raise AssertionError('Missing DLL was bypassed')
        finally:
            await b.close()
        return
    manifest = repo/'benchmarks/asr/inputs/ja.jsonl'
    rows = {r['id']: r for line in manifest.read_text(encoding='utf8').splitlines() if (r:=json.loads(line))}
    clips = []
    for ident in ('ja-ingcrowd-10-speaker_2-a311','ja-ingcrowd-01-speaker_2-a42'):
        row = rows[ident]; wav = prepared/'benchmarks/asr/data'/row['path']; assert digest(wav) == row['sha256']
        with wave.open(str(wav),'rb') as f:
            assert (f.getnchannels(),f.getsampwidth(),f.getframerate()) == (1,2,16000)
            clip = np.frombuffer(f.readframes(f.getnframes()), dtype='<i2').astype('<f4')/np.float32(32768)
        print(cell, ident, hashlib.sha256(clip).hexdigest())
        clips.append((row,clip))
    if mode == 'native':
        from puripuly_heart.core.vad.silero import SileroVadOnnx
        vad = SileroVadOnnx(repo/'src/puripuly_heart/data/vad/silero_vad.onnx')
        chunk = clips[0][1][16000:16512]
        before = vad.speech_probability(chunk, sample_rate_hz=16000)
        assert 0 <= before <= 1 and not any(p.name.lower()=='onnxruntime.dll' for p in mapped())
    try:
        for i in range(3 if mode == 'source' else 1):
            t0 = time.perf_counter(); session = await b.open_session(); opened = time.perf_counter()-t0
            events = session.events()
            try:
                if i == 0: check_binding()
                for row, clip in clips:
                    t0 = time.perf_counter()
                    await session.send_audio_f32(clip); await session.on_speech_end()
                    event = await asyncio.wait_for(anext(events), 25)
                    elapsed = time.perf_counter()-t0
                    assert event.is_final and event.text
                    print(cell, i, row['id'], ascii(event.text), accuracy(row['reference'], event.text,'ja'),
                          round(opened*1000,2), round(elapsed*1000,2))
            finally:
                await session.close()
                async for unexpected in events: raise AssertionError(unexpected)
                assert session.handoff_complete_event.is_set()
    finally:
        await b.close()
    assert not b.is_loaded
    if mode == 'native':
        vad.reset(); assert before == vad.speech_probability(chunk, sample_rate_hz=16000)
        print(cell, 'Silero before/after', before)

print(cell, os.getpid(), current_runtime_layout().host_kind, sys.version.split()[0],
      [importlib.metadata.version(n) for n in ('sherpa-onnx','sherpa-onnx-core','onnxruntime')])
asyncio.run(run())
```

To replay package pruning, copy each cell's `site-packages` into a fresh `N<cell>/site-packages`. Import `puripuly_heart.release_evidence.native_packaging_pruning` from `$repo/src`, then call `prune_runtime_dependencies(Path($root)/'N<cell>')`; keep the original rejection for each candidate. For the scratch structural trial set only `_QUALIFIED_WHEELS['sherpa_onnx_core'] = (s, 'py3-none-win_amd64')` and `_QUALIFIED_WHEELS['onnxruntime'] = (o, 'cp314-cp314-win_amd64')` **inside that probe process** and repeat. Use `llvm-objdump -p` on the staged Sherpa `.pyd` and both canonical DLLs for the ordinal/export check. The exact positive and negative invocation modes are:

```powershell
& $python -I -B -S "$root/probe.py" drive $repo $prepared $root native NBB NCB NBC NCC
& $python -I -B -S "$root/probe.py" drive $repo $prepared $root missing-dll NCB NCC
uv --no-config pip install --python $python --dry-run --offline --no-index --find-links $wheelhouse.FullName `
    --target "$root/mismatch/site-packages" sherpa-onnx==2.0.3 sherpa-onnx-core==1.13.8
```
