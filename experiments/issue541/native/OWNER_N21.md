# Owner follow-up: 26B Q8, one additional expert-cache slot with n21

**Keep the existing n22 / 2132 MiB Q8 shortlist.** The specifically requested n21 / 2135 MiB combination really allocates 668 effective slots and improved pair medians in both runs. It also raises sampled dedicated GPU charge by 411.5 MiB, exceeds the preferred 8 GiB target, and worsens the common-request P95. It is a measured tolerance-band alternative, not a stronger recommendation under the existing policy. No adoption or managed-app verification of n21 follows.

## Matched scope and reproduction

These four arms are a separate owner-question cohort, not pooled into [the shipped-default engine comparison](DEFAULT_RESULTS.md). Both sides use b12774 (`171527522610996f5f0acf12334e185156ca8f44`), the same 26B weights/package hashes and [frozen shipped-default requests](requests-default.json), Q8 K/V, SWA-full, load-none, builtin cache0, FA on, no MTP, fit off, three resident slots, and two admitted translations. The only managed argv deltas are `--n-cpu-moe 21` and `--moe-cache-mib 2135` in `q8-n21-plus1`; they were evaluated together, so their individual contributions cannot be inferred. Both sides use the same expert-trace instrumentation and the [repaired actual-device/WDDM gate](REPAIR.md). The product pin and exact tool-source hashes are recorded separately per arm; the previously reviewed candidate is the harness parent, not an attribution of these measurements to its unrepaired tools.

```powershell
$E = 'experiments/issue541/native'
& $Python -X utf8 "$E/run.py" --manifest $M --expert-trace --scenario screen `
    26b/b12774/q8/my-n22-first 26b/b12774/q8-n21-plus1/my-n21-first
& $Python -X utf8 "$E/run.py" --manifest $M --expert-trace --scenario full `
    26b/b12774/q8-n21-plus1/my-n21-reverse 26b/b12774/q8/my-n22-reverse
```

The initial n22→n21 screen was followed by one fresh reversed n21→n22 repeat because the faster first pair median warranted checking variation. `full` additionally runs a separate fresh process for same-profile restoration; timings below compare only the common first-lifecycle population unless marked otherwise. Process creation/health and prefix preparation are not included in warm completion or TTFT.

## Measured results

| Metric (first lifecycle unless specified; timings in repetition order) | n22/2132 Q8 control | n21/2135 Q8 |
|---|---:|---:|
| Confirmed CPU expert layers / effective slots | 22 / 667 | **21 / 668** |
| Actual cache allocation / host expert bytes expressed in MiB | 2131.21 / 8984.25 | 2134.40 / 8575.88 |
| Largest sampled PID dedicated charge across all lifecycles, including restart | 8,223,891,456 B / 7.659096 GiB | **8,655,380,480 B / 8.060951 GiB** |
| Serial medians, six requests each | 426.407 / 429.747 ms | **416.660 / 417.057 ms** |
| Pair-flight medians, three pairs each | 725.375 / 710.686 ms | **679.925 / 676.927 ms** |
| Common serial + paired per-request median / nearest-rank P95 (24 per profile) | 519.020 / 796.318 ms | 500.361 / **856.846 ms** |
| First prefix wall | 675.942 / 674.838 ms | 655.959 / 653.410 ms |
| Native model-loaded producer timestamp | 9127.286 / 8079.133 ms | 7302.565 / 7306.007 ms |
| First observed HTTP-ready | 9635.204 / 8618.662 ms | 7593.293 / 7579.003 ms |
| Owned CPU work (sampled user+kernel process-seconds) | 16.469 / 16.031 | 14.594 / 15.156 |
| Largest sampled working set / private commitment across all lifecycles, including restart | 10,527,313,920 / 18,561,019,904 B | 10,151,833,600 / 18,553,872,384 B |

All six first-lifecycle pair flights per profile pool to 718.031→678.426 ms median, a 39.605 ms / 5.52% improvement. Each n21 pair median beats each n22 median, but the longest n21 pair was 882.073 ms versus 877.611 ms, and per-request P95 worsened by 60.529 ms. No pair P95 is inferred from six pairs. Startup producer and observed-ready results favored n21 in this sample; the OS and Vulkan caches were not flushed or independently controlled. The readiness poll and native producer log use different clocks. CPU work decreased and sampled host working-set peak fell **358.1 MiB**; sample-window maximum private commitment was nearly unchanged. Windows shared GPU charges are separate from these values and are not additive.

The 8 GiB target is 8,589,934,592 B; the 8.1 GiB tolerance is 8,697,308,774 B. Both n21 first lifecycles reached the same 8,655,380,480 B sampled peak; that is **62.414 MiB above target** and **39.986 MiB below tolerance**. Control remains ~349.09 MiB below target. This result does not prove physical fit on a dedicated 8-GiB GPU or concurrent VRChat/desktop behavior. Holding a small estimated margin or relying on graphics driver spill is not a reason to replace the safer primary profile.

**Cache and restores.** The native logs show 21 vs 22 Q4_0 host expert layers, 668 vs 667 slots and 0 CPU-handled cache misses on both sides. In the reverse repeat the small-ubatch hit rate was 77.63%→78.89% and logical upload 34,214.17→30,972.69 MiB; larger-ubatch logical upload 18,255.64→16,803.99 MiB. These are logical cumulative engine counters including warmup, not measured PCIe traffic. Both profiles independently restored valid checkpoints after the intentional HTTP 400 missing-file control and reused 688/708 tokens. The two restored translation medians were 284.216→278.235 ms, a descriptive n=2 result.

**Safety and quality.** All six launches independently cleared the shared physical/commit and dual GPU gates. The smallest physical preflight was 16,294,481,920 B against a 16,000,000,000 B floor, and all old/new records retain the actual single raw selected WDDM row and package-reported free memory. Minimum sampled available physical RAM across lifecycles was 5,574,467,584 B; no guard tripped. The per-cycle records show all six owned children exited 0 and all sampler threads settled. Every matched request body and total input-token count agreed across arms; **82/82** non-prefix responses were HTTP 200 EOS (41 per profile). Outputs retain names, color/quantity contrasts, corrected clock times, negations and JA/Chinese meanings without format or reasoning tags. Both profiles retain the known `for me` nuance in the elevator direction. This limited sample does not establish a broad fidelity guarantee.

Raw runs are `results/owner-n21-{control,plus1}-{1,2}/`, with native logs, checkpoints' actions, host/PID samples and exact requests/responses. See [separate reduction](owner-n21-summary.json) and [hash index](evidence-index.json). Earlier engine comparisons and the managed-app shortlist remain separate and unchanged.
