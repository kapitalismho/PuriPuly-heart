# #542 — Windows transcribe.cpp v0.5.2 experiment

**Result: keep the release pin for now; shortlist v0.5.2 for Vulkan qualification.** In the actual ASR worker, the candidate cut resident Qwen Vulkan decode time by **16 ms (15.7%)** on a 4.14 s English clip and **15 ms (12.7%)** on a 3.625 s Japanese clip. It returned exactly the same text as the baseline for each input. The three CPU comparisons showed no compelling gain. Both builds needed the same local MSVC UTF-8 adjustment; the candidate needed no ASR worker Rust changes. This is evidence to qualify the upgrade if Vulkan latency or backend compatibility matters, not approval or a general speed/quality claim.

## What was built

Application source `0c3c558c4cf235d58c33680846f1c4fc6df572cc`, against [NAT-TRANSCRIBE](native-runtime.md) at audit revision `3229e8cb0d709d8a6f1864979116c932142ba7e9`. Separate scratch exports, Cargo targets and staging directories. Neither the installed app nor a pre-existing staged executable served as an A/B artifact.

| Lane | Exact Git source | GGML | Outcome |
| --- | --- | --- | --- |
| A, app pin | `8facde6fcd8fb9caa585a5788ab450df6e8ec7db`, wrapper and sys 0.4.1 | 0.26.0 | Stock compile failed; adjusted build and staging passed. |
| B, candidate | `af4ea6d44ebf23ab6b70b6d698b8bb50d2ec3982`, peeled `v0.5.2`, wrapper/sys/types 0.5.2 | 1.1.0 | Stock compile failed; adjusted build and staging passed. |

- **Same host/toolchain:** Windows x64 build 26300, AMD Ryzen 7 9800X3D (8 cores/16 threads), AMD Radeon RX 7900 XTX, AMD Vulkan driver 26.9.1 (LLPC), Vulkan device API 1.4.349. MSVC 19.44.35222.0 / VS 2022 Build Tools 17.14.36804.6, CMake 4.3.1, VS 17 2022 generator, Rust/Cargo 1.99.1, LunarG SDK **1.4.350.0**, `glslc` shaderc v2026.2. Runtime host Python 3.14.10, NumPy 2.5.1, SciPy 1.18.0, pytest 9.1.1 / pytest-asyncio 1.4.0 for the opt-in test.
- Used [the maintained release builder](../../scripts/ci/build-asr-worker-release.ps1) with `--locked --release`, x86-64-generic Rust code generation, `vulkan,dynamic-backends` and system BLAS/OpenMP off. The candidate manifest changed only the transcribe Git revision, and scoped `cargo update -p transcribe-cpp` replaced wrapper/sys and added `transcribe-cpp-types` at the same revision. No other locked crate changed.
- **Stock failure on both pins:** on Windows code page 949, MSVC reported `C2065` on `sp_space_id` followed by cascading errors in `src/arch/canary/model.cpp`, immediately after a UTF-8 `▁` in comments. Both lanes succeeded when the scratch CMake overlay added the same MSVC C++ `/utf-8` compile option. The generated `transcribe.vcxproj` in each lane showed the flag. No change to upstream source bytes, Rust worker code, the release entry point, SDK, or weights was needed. This is a shared host/build encoding issue, not a v0.5.2-only regression.
- **Fun-ASR overlay retained:** both maintained builds passed the existing upstream source and overlay-fingerprint guards; the generated translation unit still substitutes the language-name lookup. The installed header in both lanes had SHA-256 `7f8ba2cbc69bcdeac5071fbfa072f32742bab410369f810452c5fe9a645590f0`. The only extra CMake overlay content was the compiler option below.
- Two initial setup errors are not candidate failures: the first candidate export omitted the app's sibling `native/windows_version.rs`, and a scratch `LOCALAPPDATA` with forward slashes broke upstream's `mklink /J`, leading to MSBuild `FTK1011` in the nested shader-project configure. The final two builds used complete exports, distinct short-junction targets under the normal Windows build environment, and the same `CARGO_BUILD_JOBS=5` / `CMAKE_BUILD_PARALLEL_LEVEL=5`.

Both maintained stages contained 14 artifacts (one EXE and 13 DLLs): `transcribe.dll`, `ggml{,-base,-vulkan}.dll`, and the x64, SSE42, Sandy Bridge, Haswell, Skylake-X, Cannon Lake, Cascade Lake, Ice Lake and Alder Lake CPU variants. Independent SHA-256 reads matched every entry in each `asr-worker-runtime.json`. Staged totals excluding the inventory JSON were **57,381,888 B (A)** and **57,426,432 B (B)**; these are not compressed installer sizes.

| Staged file (SHA-256) | A (`3fd5a8ceb29d453bb268248b4e49bf30`) | B (`1b9be0860fd94b18aee2d4b5be6d5115`) |
| --- | --- | --- |
| `PuriPulyHeartASRWorker.exe` | `3f9e98149182082806d6daab592d5b294e594b9480cd218797d84521d4180aee` | `26bfe209a2201cb424513192bd0b49f7763771ffcba06899450a6cfbe499ba48` |
| `transcribe.dll` | `fd5ab486fd2643edd3a62ad6b18cf61d739a6bcc4e141529025dff9f0e281156` | `1c97c45062b609469767505d94af4fe413901979f603512830b4a689eef2b4b6` |
| `ggml.dll` | `93f4df581ccb2a331a149080de6f071c43efefa91deda436ba3c4b2d2433fafa` | `2a7df2c59fb1b62dd2cfe893bc37a96f584c3aee29e0d4ae8764a62bd1336e32` |
| `ggml-base.dll` | `3a950bcdef4e5a90a211278304fe31a91265fcb04c3749f8ab4f97fdfd2681d2` | `e093b6250429c2994b883c28fa48bea5c313d6ee321c9c421d4c9a0619b0ca0a` |
| `ggml-cpu-cascadelake.dll` | `1189724e9bcab1b636fe9575037b0a93dd6d2522ec745aa38ff1d48271a32ea2` | `04a47c678bec5f36195396de7dc1bf896a70c1491c212624b5d60914e6080054` |
| `ggml-vulkan.dll` | `be743316aabb2bb9066979d52c54c9902dc7cd271b1429afd665e3e1899d183a` | `8128b6072b4fa71aff82d19eba81714406f163f727397fd78f48feded9e98a44` |

## Inputs and observed behavior

Read-only installed copies of the following model assets matched source-manifest sizes and full file hashes. The actual measured speech inputs were already in the project fixture or prepared benchmark data; no weight downloads or substitutions.

| Model | Bytes | SHA-256 |
| --- | ---: | --- |
| Granite Speech 5.0 470M TurboCTC multilingual Q8_0 | 505,663,136 | `f3efdc05b85b3a764bb5bb7022e69f61cafcecc11605c881c6396a6ed07ec91b` |
| Fun-ASR MLT Nano 2512 Q8_0 | 891,271,392 | `419d350b220d5a1d398740ec1511c8ea751517f2157043a73a399b76b60f21e4` |
| Qwen3 ASR 1.7B Q6_K | 1,692,554,208 | `c75a961b7134a6c952d89797865cb0d0376876185aee04ef6d12c31c2952e4e1` |

| Frozen clip | SHA-256 of 16 kHz mono PCM16 WAV used | Independent reference |
| --- | --- | --- |
| AMI clean `en/ihm-test-AMI_IS1009c_H03_FIO089_0164816_0165230.wav`, 4.140 s, [en manifest](../../benchmarks/asr/inputs/en.jsonl), CC-BY-4.0 | `9ce5569b0b9062d4e6a433ec6f0e3f863f5df3c23f522792b0b463cf26ea25ff` | `BRIGHT COLOURFUL TRENDY TRENDY DESIGN AND STRONG` |
| IngCrowd clean `ja/ja-ingcrowd-10-speaker_2-a311.wav`, 3.625 s, [ja manifest](../../benchmarks/asr/inputs/ja.jsonl), CC-BY-NC-4.0 | `c44bdb688b29f3f53a8ad73aa7b694159c642277b9c00c4cbc50e0f290a5ba6c` | `先に友達を作っちゃえばいいかも。その、言語を話す。` |
| Project [Korean fixture](../../src/puripuly_heart/data/diagnostics/eung.wav), 1.1944375 s after resample | `77cebb81dac9d1b76e3619cdda37df13381bfd597ea469ccaf2c357877df9205` | `응` ignoring terminal punctuation, as in the existing regression test. Source WAV SHA-256 `fcbbaa5b5a548685cc6107a0b62ea43a238e0bb5570201237baaf0e9b0a03ffc`. |

- The production Python `DefaultASRWorkerProcessFactory` imported from the exact scratch app source, launched each staged Windows executable, and communicated over the actual authenticated loopback worker protocol (contract 3). Requests used two inference threads, one active decode at a time. CPU activated Self; Vulkan activated the normal two-session model and ran Self and then Peer in the same process. Both lanes used identical language hints: Granite none, Fun-ASR `ko`, and Qwen `en`/`ja` as appropriate. Qwen-on-CPU was a same-weight diagnostic, **not** a shipped Qwen route.
- Both variants returned `Bright colourful trendy trendy design and strong.` for Granite, `응.` for Fun-ASR, `Bright, colorful, trendy, trendy design, and strong.` for English Qwen on both backends, and `先に友達を作っちゃえばいいかも。その言語を話す。` for Japanese Qwen on Vulkan. Text was identical across both lanes, repetitions, and channels where exercised. The optional detected-language field was null in all these results. Both variants separately collected and passed **1/1** [existing Korean integration test](../../tests/integration/test_fun_asr_language_hint_integration.py), using its normal Python CPU provider with `source_language="ko-KR"` and the staged worker path override.
- Native activation, matching `transcribe_started` request/channel/backend, terminal text, and live Win32 module enumeration all agreed. CPU decoded with the stage's `ggml-cpu-cascadelake.dll` mapped, not its staged `ggml-cpu-x64.dll`; no Vulkan backend DLL was mapped for CPU. Vulkan discovered and activated `vulkan-index-0` (`Vulkan0`, description `AMD Radeon RX 7900 XTX`, registry index 0, 25,753,026,560 bytes reported device memory). It mapped the stage's `ggml-vulkan.dll` and the OS `vulkan-1.dll`, and the worker's strict Vulkan check passed. This rules out a whole-model CPU fallback, not use of auxiliary CPU work. An initial observer incorrectly matched the marketing name against the `name` field rather than `description`: four discovery-only workers shut down cleanly, and their non-runs are excluded. The corrected observer re-ran the complete English Vulkan ABBA series.
- Each of **20 successful replay blocks** rejected a nonexistent WAV as `audio_invalid` before decode, then transcribed the valid clip on the same worker. All 20 closed with exit 0 and the owned temporary manifest directory removed. The two initial test launcher attempts without the project venv reached no tests (`pytest` was absent once `APPDATA` was isolated); the collected test results above used the existing project venv read-only.

## Short interleaved timings, not general benchmarks

For each row, run fresh worker blocks **A/B/B/A** (Japanese Vulkan: **B/A/A/B**), serially with no ASR build running. Each block submits one first speech decode, then three resident Self decodes of the same frozen clip. Each median below represents six resident samples per variant; no first speech, Peer, or recovery request is included. `decode_seconds` starts immediately before the native session run (after WAV read) and stops when it returns. Client wall time starts just before `transcribe` and stops at receipt of the parsed terminal result, including WAV read and IPC, excluding audio capture/recording, preparation and activation. `[min, max]` is the observed native sample range, not a confidence interval.

| Case | Native A median [range], ms | Native B median [range], ms | Client wall median A → B, ms |
| --- | ---: | ---: | ---: |
| Granite CPU, English | 290.28 [280.69, 313.68] | 287.32 [276.04, 304.34] | 291.56 → 288.76 |
| Fun-ASR MLT CPU, Korean | 243.45 [241.69, 265.78] | 244.38 [234.41, 251.97] | 244.42 → 245.32 |
| Qwen CPU diagnostic, English | 959.62 [937.28, 1018.23] | 981.06 [950.78, 995.39] | 961.10 → 982.95 |
| Qwen Vulkan, English | 101.50 [100.22, 102.18] | 85.55 [83.97, 86.07] | 102.79 → 87.00 |
| Qwen Vulkan, Japanese | 119.27 [117.80, 120.97] | 104.15 [102.73, 104.97] | 120.37 → 105.32 |

Vulkan load / activation warm-up / first speech decode (native ms; within-variant chronological order): English A `1326.60 / 1944.48 / 260.98`, `1200.89 / 113.59 / 103.96`; B `1185.01 / 1586.81 / 244.66`, `1143.07 / 70.29 / 88.24`. Japanese A `1156.81 / 103.35 / 122.97`, `1142.99 / 100.65 / 122.02`; B `1137.32 / 73.33 / 105.91`, `1148.76 / 68.83 / 108.28`. OS/model-cache and driver/pipeline-cache state was not reset, so these are startup observations, not a cold-start comparison.

**Before adoption:** repeat the worker and Windows release/package path on a second relevant Vulkan driver/device and ordinary x64 CPU fallback; check the other shipped transcribe models (especially forced Chinese Fun-ASR and GigaAM) with their own frozen speech and requalify cancellation and overlapping Self/Peer use. The observed shared-Vulkan Peer requests were sequential. No microphone, VAD, GUI, caption, installer, translation, or corpus accuracy measurement ran. Do not change the Vulkan SDK or remove the language overlay based on this experiment.

## Replay

From the repo root, extract the baseline to two fresh directories under a disposable `$scratch`. Use the pre-existing Windows project Python environment read-only and point `$models` and `$data` at the existing model root and prepared `benchmarks/asr/data`, respectively.

```powershell
$base = '0c3c558c4cf235d58c33680846f1c4fc6df572cc'
$tar = Join-Path $scratch 'source.tar'
git archive --output=$tar $base native/asr_worker native/windows_version.rs rust-toolchain.toml scripts/ci/build-asr-worker-release.ps1 src tests pyproject.toml
foreach ($lane in 'a','b') {
    New-Item -ItemType Directory -Path "$scratch/$lane" | Out-Null
    tar -xf $tar -C "$scratch/$lane"
}
```

In lane B only, replace the `rev` on `transcribe-cpp` in `native/asr_worker/Cargo.toml` with `af4ea6d44ebf23ab6b70b6d698b8bb50d2ec3982`. From lane B run `cargo update --manifest-path native/asr_worker/Cargo.toml -p transcribe-cpp`. For the adjusted lanes, insert the following before the existing overlay function in **both** scratch copies of `native/asr_worker/cmake/funasr-language.cmake`; do not change the replacement, source guard or header. Omit this insertion for stock attempts.

```cmake
if(MSVC)
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:/utf-8>")
endif()
```

```powershell
$env:CARGO_BUILD_JOBS = $env:CMAKE_BUILD_PARALLEL_LEVEL = '5'
# Set VULKAN_SDK to the existing 1.4.350.0 SDK; leave the build's normal LOCALAPPDATA in place.
foreach ($lane in 'a','b') {
    Push-Location "$scratch/$lane"
    pwsh -NoProfile -File scripts/ci/build-asr-worker-release.ps1 -TargetDir "$scratch/$lane-target" -OutputDir "$scratch/$lane-stage"
    if ($LASTEXITCODE) { throw "ASR worker build failed ($lane)" }
    Pop-Location
}
# Point PYTHONPATH at the extracted src and TEMP/TMP/LOCALAPPDATA/APPDATA at owned scratch paths for runtime only.
# $python is the project venv's python.exe. Use the archived test and explicit model/worker paths.
$env:PYTHONPATH = "$scratch/a/src"
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:INTEGRATION = '1'
$env:LOCAL_ASR_MODEL_ROOT = $models
Push-Location "$scratch/a"
foreach ($lane in 'a','b') {
    $env:ASR_WORKER_PATH = "$scratch/$lane-stage/PuriPulyHeartASRWorker.exe"
    & $python -m pytest -o addopts='' -p no:cacheprovider --basetemp "$scratch/pytest-$lane" -v tests/integration/test_fun_asr_language_hint_integration.py::test_korean_hint_keeps_ambiguous_korean_speech_in_korean
    if ($LASTEXITCODE) { throw "Korean regression failed ($lane)" }
}
Pop-Location
```

For the timed blocks, use the prepared English/Japanese WAV directly. Reproduce the Korean WAV using the test's `load_audio_wav` / `gcd` / `resample_poly` sequence, then pass the float32 result to the app's `puripuly_heart.providers.stt.local_cpp._write_audio`. Verify the hashes above and every inventory entry before starting. The core of a block with `stage`, `model`, `wav` as `Path` objects and `backend`/`hint` set per case is:

```python
from time import perf_counter
from puripuly_heart.app.adapters.asr_worker_process import DefaultASRWorkerProcessFactory

async def block(stage, model, wav, backend, hint):
    factory = DefaultASRWorkerProcessFactory(executable_path=stage / "PuriPulyHeartASRWorker.exe")
    worker = await factory.start(mode="persistent")
    try:
        gpu = backend == "vulkan"
        device = (await worker.discover())[0].device_id if gpu else "cpu"
        print(await worker.activate(model_path=model, backend=backend, device_id=device,
                                    channel=None if gpu else "self", n_threads=2))
        for i in range(4):
            start = perf_counter()
            result = await worker.transcribe(request_id=f"self-{i}", channel="self",
                                             audio_path=wav, language_hint=hint)
            print(i, result, perf_counter() - start)  # i=0 is first speech, not resident
    finally:
        await worker.close()
        await factory.close_pending_startups()
        assert worker.lifecycle_receipt()["exit_code"] == 0
```

Run `asyncio.run(block(...))` once per lane in the order specified above; retain the `transcribe_started` events with matching request IDs and, while active, compare mapped modules with that stage (Win32 `EnumProcessModulesEx`, or PowerShell `Get-Process -Id <owned PID> -Module`). For the neighboring checks, request the same WAV on Peer after the Vulkan Self loop, then a missing path on Self, then the original Self WAV. Do not put those into the resident timing set.

The app host, capture, discovery of unrelated apps, accounts, providers and telemetry were not started. Only the worker's authenticated local endpoint was exercised. Removed the disposable source/build/data/results copies and four owned upstream build junctions; a scoped process query found no owned worker remaining. Existing model and benchmark roots, normal Cargo dependency cache, driver caches, installed app, and user settings were not cleaned or modified by hand. No product dependencies were adopted.
