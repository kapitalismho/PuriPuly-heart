# #541 — Which llama.cpp profile should PuriPuly use?

**Recommend b12774 with the existing settings for E4B CPU and E4B Vulkan. For 26B Vulkan, recommend b12774 with Q8 K and V, retaining the 22 host-expert layers and 2132 MiB expert cache.** These are recommendations for a separate adoption decision. This experiment changes no shipped executable, model, profile, or user setting.

## What changed the decision

Same weights, inputs, rendered prompts and request shape. Each cell below gives the **median time in milliseconds from releasing a Self/Peer pair until both non-streaming responses completed**, separately for two native runs (three pairs per run). CPU queued the second request; Vulkan allowed two active requests. These are not audio, app-event, or first-token timings.

| Track | Shipped b11537, F16 | b12774, same settings | Recommended profile | Tradeoff |
|---|---:|---:|---|---|
| E4B CPU | 1414 / 1367 | 848 / 816 | b12774 F16, mmap, MTP 3/2, threads 4/12 and draft 1/1 on this host | First prefix also fell from 3355 / 3513 to 2188 / 2098 ms. Disabling MTP cost latency. |
| E4B Vulkan | 556 / 480 | 297 / 300 | b12774 F16, mmap, FA on, no MTP, threads 4/4 | Faster completion, but sampled dedicated GPU memory rose from 2.734 to 2.982 GiB and the server used more CPU time. |
| 26B Vulkan | 872 / 836 | 722 / 728 | b12774 **Q8 K/V: 707 / 705 ms**; other settings unchanged | The stock upgrade exceeded the 8.1 GiB tolerance. Q8 brought peak PID dedicated usage down to **7.659 GiB**, 348.84 MiB below the preferred 8 GiB target. |

On 26B, the sampled maxima were 8,692,244,480 bytes (shipped), 8,699,822,080 (engine alone) and 8,224,153,600 (engine plus Q8). The engine accounts for most of the latency difference; Q8 primarily buys memory headroom. Reducing the expert cache also saved memory, but was slower. Offloading some cache misses to the CPU reduced uploads but increased CPU time and pair latency. There was no consistent 26B model-load improvement. These are sampled server-process charges on a 24 GiB RX 7900 XTX, not proof that the desktop or another application fits on an 8 GiB card.

The [native comparison](native/RESULTS.md) gives serial and individual-request distributions, absolute load/readiness/prefix times, resource views, all single-setting arms, and the reasons for stopping or deferring each one. Examples: disabling the E4B builtin RAM cache reduced host commitment but slowed paired requests; it did not turn off the app’s file checkpoints. CPU FP8 completed one compatibility request, not a quality or performance qualification. No measured SSE readiness benefit or OS-cold startup claim. The current one-second health poll remains unchanged.

## What the app and output review establish

- The [managed app proof and original journals](app/APP_PROOF.md) cover **21 completed translations in six fresh Windows source-host lifecycles**, seven per recommended profile. Each pair reached the correct channels; the observed native active maxima were CPU **1**, Vulkan **2** on each model. Each profile cancelled active work without a stale publication, completed a fresh turn, reaped its child, restarted with persisted selection, and reused its own checkpoints. These are application qualification runs, not a second engine-speed benchmark. Capture/ASR and physical presentation were not exercised.
- The native runs produced **552 translations**: 373 E4B and 179 26B over ten distinct synthetic inputs. Bounded semantic review found no new material failure pattern attributable to the recommended profiles. Names, counts, corrected times, negation, and plain output generally held. E4B sometimes softened “Not today” to “I don’t think today will work”; elevator directions sometimes became “in the elevator” or added “for me,” including on the old engine. The Chinese sentence used an unsupported `zh` identifier and a fallback source label: it tests a prompt switch, not properly configured Chinese translation. Repeated samples are not independent quality cases; production-style sampling is not byte-deterministic.
- An initial b11537 CPU run stopped at the available-RAM guard after 16/19 translations; all timed serial and pair requests preceded the stop. The repeat completed. Early 26B launches were vetoed, then admitted only when headroom recovered. The [app record](app/APP_PROOF.md) also retains failed harness attempts. No VRChat workload, frame time, headset, or release qualification is claimed.

## Replay from the evidence branch

1. Use Windows x64 and a Python 3.14 environment with the project's dependencies. In a disposable worktree at **product** `2c64b3d208b2853f0d0c2142a6253a50b907698d`, copy only `experiments/issue541` from this evidence revision. Do not run against modified product sources. The native runner reads `windows_metrics.py` from the repository's historical Git object; if absent in a shallow clone, fetch `c451f1b04a940f8d3e297ca58d13eefc338baee8` from this repository before starting.
2. Use the four complete official packages (separate directories `<runtime-root>/<b11537|b12774>/<cpu|vulkan>`) and the existing exact managed model installations, including the E4B drafter. [Prerequisites](prerequisites.json) pins release URLs, archive/directory hashes, models, hardware and driver. `v1.1.0` and nightly `b12774` identify commit `171527522610996f5f0acf12334e185156ca8f44`; b11537 identifies `8e2d31e0eb658d0382d3106a61369dff81f0c080`. Do not replace only the executable or claim the candidate is the shipped pin.
3. From that worktree, generate a **new, private** manifest outside the repository on the model volume. `$Python` is the project interpreter; `$E4BDir` and `$Gemma26BDir` each contain their `installed-manifest.json` and model files. The following hashes the inputs; it does not copy weights or change the user's installation.

   ```powershell
   & $Python experiments/issue541/prepare_manifest.py --runtime-root $RuntimeRoot `
     --e4b-dir $E4BDir --gemma26b-dir $Gemma26BDir --out $Manifest
   ```

4. Follow the [native replay](native/METHOD.md) for single-factor arms and fresh repeats, then the [app commands](app/APP_PROOF.md) for each shortlist. Use a single inference process at a time, new result labels and isolated writable state. Never share KV files across engines/profiles or lower an admission threshold to get a result. [Frozen requests](native/requests.json), [per-arm reductions](native/summary.json) and the [raw-file hash index](native/evidence-index.json) are included; machine-local paths, KV snapshots, weights and runtime binaries are not.
