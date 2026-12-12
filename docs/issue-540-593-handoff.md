# Issues #540 and #593 — stopped-work technical handoff

## 1. Status and instruction for the next owner

**All experiments are stopped at the owner's request. This document records the stopped state; it does not authorize resumption.**

The integrated candidate is not declared ready for the one-wearing headset experiment. The latest completed native research is T11. T12 contains four unsealed source drafts and has never been executed. The maintained verification-protocol repair is tested but uncommitted and has not received its planned independent code review.

Do not automatically resume a build, probe, analyzer, packaging operation, rehearsal, application launch, SteamVR session, or headset trial from this handoff. Obtain a new instruction to resume. Preserve the existing successful, failed, and incomplete evidence.

Stop acknowledgements:

- The native experiment author reported no running owned native, compiler, analyzer, shell child, or service. The GPU/Cargo lease is free. It was released after T11 and was never acquired for T12.
- The operator owner reported no running owned processes and froze the six maintained changes without additional edits or checks.
- The T12 researcher stopped during preliminary source review and owned no live process.
- The packager stopped without a new build, check, stage operation, seal, rehearsal, or edit.
- No new commit, push, PR, merge, issue closure, Project update, or GitHub publication was performed for this stop-and-document request.

The original implementation and integration obligations remain **paused and incomplete**, not cancelled, accepted, or silently reduced.

## 2. Why this work exists

[#540](https://github.com/kapitalismho/PuriPuly-heart/issues/540) began with main-text motion experiments. The owner clarified that motion should apply to caption turns and their arrangement, rather than moving only the text inside an otherwise stationary caption.

Several mockups and handoffs followed. An important handoff incorrectly identified the selected motion as continuous push at 240 ms. The owner corrected this: the selected mockup was **Basic scroll at 220 ms**. The authoritative public correction is [issue comment 7526701198](https://github.com/kapitalismho/PuriPuly-heart/issues/540#issuecomment-7526701198). The older [continuous-push handoff](https://github.com/kapitalismho/PuriPuly-heart/issues/540#issuecomment-7525639669) and [simplified-push note](https://github.com/kapitalismho/PuriPuly-heart/issues/540#issuecomment-7526505829) must not override that correction.

[#593](https://github.com/kapitalismho/PuriPuly-heart/issues/593) adds local Japanese furigana, Korean romanization, and Mandarin pinyin. The owner subsequently requested bringing that work into the #540 candidate so that readings and motion could be assessed together during one headset-wearing session.

The integration exposed three separate concerns:

1. Fitting readings into the existing two-slot caption footprint without changing motion anchors or caption lifetime.
2. Reducing the native renderer's image-storage cost from an earlier, much larger Basic scroll candidate.
3. Understanding a few native raster differences without waiving the owner's requirement for independent pixel correspondence.

The owner then requested broader architecture studies, a memory-versus-compute explanation, and specific pixel-stability research. Those studies did not authorize adopting a new renderer architecture. The final instruction was to stop all experiments and leave a detailed English record.

## 3. Authority and source hierarchy

Use these sources together:

- The actual #540 and #593 issue discussions, including the Basic scroll correction above.
- The later owner decisions in this working session.
- The local integration agreement: `build/issue-540/readings-integration/owner-contract.json`.
- The actual candidate and its original execution artifacts, rather than a success summary alone.

The local agreement is important because later integration decisions are more specific than older issue text. In particular:

- The original 240 ms continuous-push selection is withdrawn.
- “Always put the newest caption in the bottom slot” and “leave an empty slot on expiry without moving anything” are withdrawn placement rules.
- The old 24.1 MB estimate is not the current implementation's memory figure.
- The public correction's older texture-bounds mechanism is not the current three-image/full-UV implementation contract.
- The earlier #593 height-growing layout and the proposed universal 0.8 main-font scale are not the approved integration policy.

Public-record drift remains possible because this preparation step did not authorize publishing the later local integration decisions back to GitHub. Do not assume that an older issue paragraph supersedes the later explicit owner agreement.

### Authorization boundary before the stop

The preparation work allowed implementation, combined offline/desktop verification, and preparation for one wearing. It did not authorize headset or SteamVR initialization, provider use, publication, PR creation, merge, or issue closure. The current stop instruction additionally suspends ongoing experimentation and execution.

## 4. Approved behavior to preserve

### 4.1 Basic scroll

- Duration: **220 ms**, not 240 ms.
- Curve: `cubic-bezier(0.215, 0.61, 0.355, 1)`, the specified ease-out-cubic curve. Do not substitute an arbitrary polynomial merely because it is also called cubic easing.
- The visible captions move as one column. The window/background and optional speaker divider stay fixed.
- Animate the actual displacement of a surviving caption when its arrangement changes. Do not assume that every transition travels one full slot.
- A lone Self caption is centered. A lone Peer caption occupies the bottom slot. Two captions follow presenter order.
- A newly entering caption is part of the moving column and rises with it when the arrangement requires motion.
- An evicted, expired, or cleared caption disappears immediately. It does not remain visible to complete an exit animation.
- Expiry can move the surviving caption to its new legitimate position.
- If no survivor changes position, do not invent a scroll merely because a caption arrived.
- A same-turn revision or secondary translation fill updates in place. It must not restart an active motion.
- Retarget from the last **successfully submitted** visible pose, not merely the most recently computed pose.
- Clear, disable, shutdown, and retirement must not allow stale content to reappear.
- The first-caption-on-empty effect remains an owner choice. The preparation candidate uses no extra effect provisionally; this is not a final aesthetic decision.
- Secondary-line fill has no separate effect.

The mockup's 173 px and approximately 87 px distances describe desktop medium geometry. They are examples of full- and half-pitch movement, not universal production constants.

### 4.2 Reading layout

The owner selected `approve_main_090_common_layout` and then `main_090_keep_base_omit_unfitting_role_guides`.

- Keep the fixed two-slot panel footprint. Do not enlarge it when readings are enabled.
- For reading-eligible main text, use `min(ordinary width-fitted size, 0.9 × preset main size)`. Do not compound an existing ordinary shrink by multiplying it again.
- Keep secondary text size, guide size, and the existing guide-size floors.
- Retain two main rows and one secondary row. Do not introduce a reading-specific one-main-row cap.
- Use actual shaped ink and safe separation; reclaim unused internal space where appropriate.
- If guides do not fit, preserve the base caption and omit guides for a whole role. Try **both roles → secondary only → primary only → neither**.
- Preserve whole source-aligned units, grapheme clusters, aliases, and provenance. Retain ordinary wrapping/ellipsis and the existing oversized-single-pair omission rule.
- Reserve space before conversion. Never delay the base caption while waiting for a reading.
- A late guide must not move established vertical rails, change fonts, move the slot/divider, re-admit the caption, extend TTL, or restart its 220 ms motion.
- One within-slot horizontal word reflow remains allowed.
- Readings-off layout and History/Dashboard font behavior remain unchanged by this overlay fitting policy.

The expectation that usually only one role needs readings is an owner usage assumption, not telemetry. Both one-sided arrangements and simultaneous readings on both roles still need to remain supported.

### 4.3 Native resource and publication constraints

The approved candidate keeps two full-UV output images and one fixed-capacity precomposed column at 3072 px width. It does not add an image per caption or reshape text at each motion pose.

Preserve the existing over-capacity canonical-still exception. Extreme combining-mark input is not a reason to truncate valid input or silently replace it with a specially chosen example. A grapheme cluster can contain multiple combining marks; one accent per character is not a safe bound.

Do not describe the entire frame path as allocation-free: existing readiness EVENT-query creation and `Arc` allocations remain. Producer GPU completion is also not proof that SteamVR has retired a submitted texture.

## 5. Candidate and uncommitted state

| Item | Pinned identity |
|---|---|
| Original #540 integration baseline | `12c2df0502b5e93c2e231573bd73d442522543a4` |
| Frozen #593 donor | `dbab6e655618f571a02b9330d8bf437ede9e070d` |
| Latest committed integrated candidate | `ecb7e09d0760169df95f0dcd935e124a23c83f03` |
| Last native product-source change | `87b90538c908de56096aa89e0ac6913e0eae55bb` |
| Native tree | `7fc9f6cbd6bea8cdaeb6ea1bf2be9c9e9160a247` |
| 91-input native source manifest SHA-256 | `88134817f7074dd7c381128a4b2fb4b751f6c901194dde5dd4b76d3a3474858f` |
| Production native executable SHA-256 | `99a03a85ede22badee71c2b979720f54077f8483b068b647c5eda082798f16af` |
| Trial executable SHA-256 | `a5eabaa564e1462a99c283d7430a9f873e2f0007c79c24f2f27edb7e857fc35a` |

Native inputs were byte-identical between the native pin and the committed integrated candidate. A full-repository commit label alone is not a substitute for checking whether the relevant inputs changed.

The following maintained changes are **uncommitted and frozen**:

- `scripts/vr_caption_context_stock.py` — new context-stock evidence validation.
- `scripts/vr_caption_rest.py` — versioned same-mode correspondence alongside cross-mode comparison.
- `scripts/vr_caption_trial.py` — admission and fingerprint integration.
- `tests/scripts/test_vr_caption_context_stock.py` — new meaningful correspondence and tamper cases.
- `tests/scripts/test_vr_caption_trial.py` — affected admission tests.
- `docs/verification.md` — changed reusable verification boundary.

This handoff document is an additional documentation-only change. No commit was made after the operator's final checks. Preserve any unrelated user changes; this list is an ownership record, not permission to reset the worktree.

## 6. Memory: what the numbers actually mean

All MB values in this section use decimal bytes. Image payload is not the same as total VRAM usage, GPU residency, process RAM, or SteamVR's own storage.

| Configuration | Declared image payload |
|---|---:|
| Earlier handoff design estimate | Approximately 24.1 MB |
| Earlier Basic scroll candidate, Normal | Approximately 108.0 MB |
| Current two outputs + one column, Normal | 32,587,776 B |
| Current two outputs + one column, Large | 34,283,520 B |
| Hypothetical direct replay into two Normal outputs | 19,464,192 B |

Current Normal arithmetic:

- Two outputs: `3072 × 792 × 4 × 2 = 19,464,192 B`.
- One column: `3072 × 1068 × 4 = 13,123,584 B`.
- Total: `32,587,776 B`.

Current Large arithmetic:

- Outputs: `22,855,680 B`.
- Column: `11,427,840 B`.
- Total: `34,283,520 B`.

The earlier 108 MB figure was not caused by adding a new extreme-input exception. It described a different image arrangement. The 24.1 MB design estimate and current implementation are also not directly interchangeable.

Previously observed offline warm DXGI LOCAL charges were 52,772,864 B for Normal and 57,286,656 B for Large; NONLOCAL was 2,826,240 B. These are scoped driver-accounting observations, not total/resident VRAM measurements. They do not include an observed SteamVR copy count or headset compositor cost.

[INFERENCE] Removing the Normal column would save 13,123,584 B, or about 40.3% of this declared image payload. It would not prove a 40.3% reduction in whole-application VRAM. No direct-replay implementation or measured compute comparison was completed.

## 7. Why pixel evidence became a separate investigation

Several meanings of “pixel stability” must remain separate:

1. **Baseline correspondence:** does the candidate match an independent ordinary rendering under the specified conditions?
2. **Noninterference:** can updating one caption or line change pixels belonging to otherwise unchanged text?
3. **Repeatability:** does the same content and pose reproduce the same raster after the relevant histories?
4. **Optical motion quality:** do thin strokes remain readable and avoid objectionable shimmer while moving at fractional positions?
5. **Headset presentation:** what does the wearer actually see after the compositor and headset optics?

A pass in one category does not establish the others. In particular, T10 closed a bounded baseline-correspondence requirement. It did not establish general noninterference, identify a driver mechanism, or measure optical stability in a headset.

### The original residuals

After other differences were investigated, four physical opaque pixel coordinates remained disputed:

- G8 `half-rest`: `(1618,293)`, `(1620,296)`, `(1618,309)` in the upper Korean `hakgyo` guide.
- G12 `overflow` / `overflow-hold`, and G13 `cue-removal`: `(1569,270)`.

These were not simply missing alpha. At G7 the three guide values were 175, 239, and 64 in all arms. At G8 the SCROLL candidate changed to 191, 255, and 80, while the old stocks and OFF candidate retained the earlier values. At the other coordinate, the opaque gold pixel had premultiplied BGRA `[0,13,16,255]`; black/gold outcomes differed across the recorded generations and histories.

The original OFF-versus-SCROLL rest comparisons are still unequal. They must not be rewritten as exact equality or removed from the record.

The owner explicitly required sufficient independent rendering correspondence before declaring the experiment prepared, rather than waiving those pixels. That narrow requirement was satisfied by T10 and independently adjudicated. The broader preparation task was not thereby completed.

## 8. Native investigation chronology

| Investigation | Observed result | Boundary |
|---|---|---|
| Flush between upper/lower work | No effect on the residual issue | A first attempt's COM/TLS destructor failure was retained; later corrected diagnostic runs exited normally |
| Full-height ordinary stock target | Removed 238 alpha-only comparison differences; opaque residuals remained | Established that mismatched physical target geometry had confounded earlier comparisons |
| Divider-batch probe | Splitting the divider batch did not remove the residuals | Full raw source and final viewport were examined; the second pass changed divider pixels only |
| T7 command-stream probe | Public drawing programs and relevant actual arguments matched despite raster differences | Did not establish identical internal engine state |
| T10 context-matched stock | 64 whole-image comparisons matched exactly; all 26 native prefixes and CPU analysis exited 0 | Bounded independent correspondence, not causal identification |
| T11 writer-view/clip probe | No detected pixel effect in the tested G8 SCROLL prefix | A negative causal experiment, not a stability improvement |
| T12 separate painting context | Stopped during authoring/preliminary review | No sealed source, executable, run, or result |

### 8.1 T7: what matched

The actual `ID2D1CommandList::Stream` and path geometry were inspected after rendering. The comparison covered public commands, path segments, brushes, strokes, transforms, offsets, order, DPI, antialiasing, blending, interpolation, composition, and actual D3D descriptions. No unsupported commands were silently skipped. G8 included nine rows and 17 stroke/fill pairs; G13 included seven rows and 29 pairs. A changed path-coordinate bit was detected by the diagnostic comparator.

Known environment differences included bitmap options, full-target clipping, bounds-query conditions, and prior target/pose history. Matching the public program did not establish that Direct2D's internal realization/cache/batch state was identical.

### 8.2 T10: accepted independent correspondence

Directory: `build/issue-540/readings-integration/context-stock-87b90538/attempt-1/`.

T10 used:

- Two historical controls, reproducing all 16 archived old-stock rasters.
- Eight candidate endpoints: OFF and SCROLL at G7, G8, G12, and G13.
- Sixteen independently started stock endpoints: two references for each mode/generation pair.

The stock path derived its chronology and poses from the fixture and its own logical 90 Hz scheduler and Bézier calculation. It did not consume candidate pixels, candidate poses, production progress, or the candidate's crop/rebase plan as its reference input. Histories were compared afterward.

Each reference used its own ordinary layout/font/closed-vector work and its own device/context. It painted the whole 3072×1068 canonical image. Its zero reference copied the full-width viewport into a distinct physical 3072×792 target and drew the ordinary divider there. It did not assemble a reference by patching candidate pixels or cropping only selected content boxes.

All 64 whole-image comparisons were exact: full raw column, both alternating zero-pose outputs, and actual publication against the appropriate independent reference. SCROLL G7's actual publication was moving at 59.4674 px; it was not substituted with a zero-pose frame. The outermost raw alpha-bit and physical divider green-bit negative controls were detected. Source pixels remained unchanged by subsequent zero-pose composition.

The independent critic also decoded the original offline trial PNGs at five relevant milestones for both modes: all ten whole RGBA images matched their designated submitted stock references after the producer's premultiplied-BGRA conversion. `overflow` and `overflow-hold` legitimately shared G12 and its publication on each side.

Accepted conclusion: **under the declared observed environment/history, independent ordinary rendering produced each covered mode's exact raster.**

Not established: which internal engine mechanism caused the old difference, invariance across histories/devices, improved temporal quality, or headset appearance. Poll counts and wall-clock timings were not claimed to match.

### 8.3 T11: completed negative view/clip experiment

Directory: `build/issue-540/readings-integration/g8-view-clip-87b90538/attempt-1/`.

Ten stopped prefixes covered two fresh replicas of five arms: natural control, and the four combinations of writer bitmap options 1/3 and no/full-target clip. Both views in a factor arm wrapped the same D3D texture. The intervention was applied only to G8 semantic painting; earlier history stayed fixed. Pose composition continued to sample the original view after the writer ended and detached.

The independent audit checked 310 artifact hashes. Both controls reproduced the archived T10 captures. Each prefix matched 432 normalized context records and 14 retained-history events, including cross-generation child reuse. Both command trees and all 17 ordered stroke/fill pairs matched. All 30 recorded pose draws sampled the original view.

All six contrasts were zero across five complete captures: raw column, fractional arrival, settled output, and two zero-pose outputs. Twins matched; replay did not modify the source. A one-bit blue-channel change at `(3071,1067)` was detected.

All ten native processes and the analyzer exited 0 and were cleaned up. The three historical G8 stock differences remained in every arm.

Conclusion: **these writer-view and clip changes, applied at G8 under this fixed history, did not explain or fix the residuals.** Do not generalize that to every history or every context-isolation strategy.

### 8.4 T12: exact stopped state

Directory: `build/issue-540/readings-integration/g8-paint-context-87b90538/`.

Exactly four private unsealed drafts were left:

- `paint_context.rs`
- `freeze.py`
- `run.py`
- `analyze.py`

There is no completed freeze/materialization, `geometry.json`, `sealed-source`, instrumentation patch, source binding, accepted source preflight, build, executable, attempt directory, capture, analyzer run, or result. T12 was stopped by the owner, not by a failed experiment.

The plan was twelve G8 prefixes: natural, allocated-but-unused sibling context, and reserved semantic-paint context; each in OFF and SCROLL with two replicas. The proposed sibling context would come from the existing Direct2D device. Recording, bounds queries, pose drawing, and divider drawing would remain on the original context.

Preliminary review exposed an important qualification: OFF and SCROLL have different semantic prefixes as well as different pose histories. Their first cues read `OFF | no motion` and `SCROLL | Basic scroll 220 ms`. A whole-G8 comparison would therefore describe equal current content after different prefixes, not isolate pose activity alone.

A potential G7→G8 protected region had widened glyph-outline measurements as provenance, but no region was accepted. Geometric bounds are not a proof of exact raster coverage, and the unchanged guide and revised secondary line were separated by only about 2.35 physical pixels geometrically.

There is no T12 conclusion about context isolation, first-raster stability, memory, or production suitability.

## 9. Architecture research: findings and tradeoffs, not adoption

### 9.1 Current precomposed column

The current design rasterizes a semantic generation into one column and moves it through one bitmap-filtering step per pose. It avoids re-running vector coverage calculation at every motion pose. It does not guarantee that repainting the column after an unrelated text update preserves every unchanged pixel.

[INFERENCE] Keeping a canonical raster is a simpler control for repeated fractional motion than regenerating vector coverage at every pose. This is not a measured claim that it always looks sharper or less blurry in a headset.

### 9.2 Direct vector replay into two outputs

This is the leading low-image-memory alternative, but was not implemented or benchmarked.

For an unchanged scene rendered at 20 motion poses, the structural work changes from approximately one vector raster plus 20 bitmap compositions to 20 vector replays. Both output images would not be painted simultaneously; the unpublished output would be prepared and then published under the existing ownership protocol.

This does not mean total work becomes 20 times larger. Shaping could remain cached, bitmap sampling is removed, and output clearing/divider/readiness/submission remain common costs. The compute balance depends on scene complexity and the actual device. Instrumented correspondence probes are not performance benchmarks.

[INFERENCE] Direct coverage at fractional positions might look sharper in some cases or shimmer more in others. Removing bitmap resampling does not by itself prove better pixel stability.

### 9.3 Partial damage and retained pixels

The least image-expensive noninterference proposal was role/line-level damage within the existing column. Whole-turn caching is insufficient for G8: its secondary text changed while the primary/guide should remain visually unchanged.

A meaningful guarantee would preserve all premultiplied BGRA bytes outside the predeclared old/new influence of changed paint, relative to the last successfully submitted generation. Influence must include actual ink, antialiasing, overlap, and paint order, not just a nominal slot rectangle. A late guide may legitimately affect within-slot horizontal layout; those pixels must not be frozen incorrectly.

Partial clearing and replay could keep the same three declared images when source mapping stays fixed. A full repaint after relocation, uncertain bounds, or device change is content-safe but is not the same as a pixel-retention guarantee.

There is a publication/lifetime trap: an unsubmitted generation B can overwrite the single source that previously contained submitted generation A. If B is rejected and C restores A's semantics, generation IDs do not restore A's old raster bytes. The submitted viewport cannot generally reconstruct the source: it can be fractionally filtered, clipped, overdrawn by the divider, and missing offscreen ink.

A simple whole-column backup would add 13,123,584 B in Normal. Copy-on-write, undo storage, or spare-area packing might change that cost but were not implemented or measured. Do not promise complete cancellation/rollback stability for free.

Retaining old pixels can also conflict with the current fresh-stock correspondence contract. At the G12→G13 disputed coordinate, preserving old SCROLL gold would agree with its fresh result, while preserving old OFF black would disagree with its fresh result. Adopting history-dependent retained pixels requires an explicit contract decision rather than silently changing the oracle.

### 9.4 Groups, atlases, masks, and realizations

- Retained raster groups should merge interacting ink/filter footprints. Independently filtering adjacent layers and then blending them is not always equivalent to precomposing them and filtering once.
- A dense column plus an additional 3072×512 BGRA atlas would add 6,291,456 B; that size is an example, not a proof that arbitrary content fits.
- Glyph masks are not automatically equivalent compression for whole shaped runs with stroke/fill order, colors, opacity, bidirectional text, overhang, and source-unit preservation.
- Explicit geometry realizations freeze geometric work, not final coverage pixels. Tolerance, scale, device support, hidden storage, and appearance differences need separate evaluation.
- A tiled strip or reduced-size band is an unimplemented alternative with edge, overlap, filtering, and capacity questions, not a ready replacement.
- Multiple overlays or a single overwriteable output would introduce presentation/ownership risks. No such architecture was approved.

### 9.5 API facts worth retaining

- Bitmap options 1 and 3 are bitmap options, not device-context options. `CANNOT_DRAW` specifies input eligibility; it is not documented as a selectable antialiasing algorithm.
- A sibling context must be created from the existing Direct2D device if it is to share that resource domain. The existing helper that creates a new Direct2D device cannot be called twice and assumed to provide sibling contexts.
- Bounds queries currently occur before the switch to 72 DPI, with the original context at 96 DPI. Moving them to an always-72-DPI context can change extent, origin, and capacity.
- Current source preparation and pose composition restore 96 DPI and the ordinary target bitmap, not a null target. An earlier abbreviated handoff saying otherwise was corrected.
- Pose composition samples full width but an actual ink-height source rectangle; do not assume every pose reads the entire column or viewport payload.
- Direct2D `Flush` is not a general reset of raster state and is not the same as flushing the associated D3D context.
- A full-looking explicit clip is not automatically equivalent to no clip. Its transform and antialiasing mode matter, although T11 found no effect for its bounded case.

## 10. Maintained verification repair at the stop

The old rest gate required exact equality between OFF and SCROLL images. T10 supports a different, explicitly scoped guarantee for covered frames: each mode must match its own independently generated context-stock reference.

The frozen repair records `decoded-rgba8-context-stock-v2` and keeps historical cross-mode results visible. It must not become a pixel whitelist, tolerance, “matches either stock” shortcut, or a fabricated sixth Rust oracle group.

The implemented contract is intended to:

- Bind native sources, production/trial binaries, assets, diagnostic evidence, actual frames, and proof artifacts.
- Select the reference from declared case/context/mode/generation/publication identity before inspecting pixels.
- Check both independent witnesses rather than accept either one opportunistically.
- Keep exact cross-mode comparison for uncovered pairs.
- Preserve holds and repeat coverage.
- Treat G7 moving publication separately from rest frames.
- Rebind capture/proof/executable/source hashes before prepared-session runtime access.
- Reject old prepared receipts.

Recorded checks after the last protocol code edit:

| Check | Result |
|---|---|
| `tests/scripts/test_vr_caption_context_stock.py` | 19 passed |
| `tests/scripts/test_vr_caption_trial.py` | 37 passed |
| Ruff | Passed |
| Black check | Passed |
| CPU-only original-capture comparison | 48 frame pairs checked: five covered pairs / ten PNGs matched their own references; 43 uncovered pairs matched across modes |

Negative coverage included wrong mode/generation, duplicate-run witnesses, missing holds/artifacts, wrong pixels in both modes, G7 zero substituted for moving publication, raw-tail/divider tampering, and proof/capture changes after preparation. Initial failed checks were preserved.

Two other importers were inspected for applicability: `vr_caption_case_evidence.py` uses unchanged `png_digest`, and `vr_caption_qualification.py` uses unchanged `decoder`. Neither consumes the changed comparison result; their test files were not rerun merely because they import the module.

**Not yet done:** the planned independent review of this code repair, its selective commit, integration into the private packaging loops, final stage sealing, qualification, and the 17-child offline rehearsal. Passing local tests is not a completion verdict for the one-wearing package.

## 11. Other retained integration evidence

### Desktop R4

At committed candidate `ecb7e09d`, the desktop evidence includes 293 Python tests, 30 mounted Flutter tests, formatting/analyzer checks, and real owned-window observations. The independent review verified 415 artifact hashes.

Observed cases included Normal phases, Tiny full-size `がっこう` guides, omission when the guide could not fit, late guides across five moving frames, fixed divider behavior, retarget/reverse, clear, and fresh display. Tiny's established base ink tops at 88/107/127 were preserved; existing base spacing was not silently redefined to make guides fit.

These are actual HWND captures, not physical screen scanout or headset evidence. Earlier R2/R3 failures were retained.

### Actual application R5

One real application/CLI input `같이` used installed `ko_pron` 1.3 and produced `gachi` with source range `[0,2)` on the same turn. No fake or delayed conversion callback was substituted.

- Base bridge publication preceded the callback by 31.160 ms.
- Frame 004 captured base-only text, but its capture began 6.635 ms **after** the callback. There is no pre-callback HWND capture.
- Frame 005 showed the base and guide.
- The original eight-second deadline remained unchanged; removal occurred 11.864 ms after it.
- Final frame 074 exactly matched the initial idle “Lock” window, not a completely black image.
- There was no clear/resubmit sequence used to manufacture expiry success.
- Effective context was confirmed off before the stimulus; saved intent and effective state were distinguished.
- Translation/Peer were disabled and capture channels inactive/unattached.
- A deny proxy rejected one connection. This is not evidence of zero attempted network activity.
- Owned processes and profiles were cleaned up normally. Four earlier failed attempts without stimulus were retained.

The independent review checked 37 artifact hashes. Executable/engine and immutable loader-file provenance were recorded; the proof did not claim observing the ELF bytes mapped in process memory.

### Core and original native checks

Retained core evidence covers 768 tests across 17 relevant files, including the separate History coverage, with style checks. Earlier operator coverage and subsequent affected checks are recorded in their own receipts; do not combine overlapping counts into a misleading grand total.

At native pin `87b90538`, all 114 focused native tests and all 18 individual offline case variants passed. That individual-case success did not make the old paired-image gate pass. Native evidence includes the repaired slide redraw cases, reading measurements, and omission controls. None establishes SteamVR compositor behavior.

## 12. Evidence index

Paths below are repository-relative. Most `build/` artifacts are local/ignored and are not made durable merely by committing this Markdown file. Preserve the actual directories separately if this worktree is moved or cleaned. A hash is an integrity locator, not a replacement for the underlying artifact or an execution claim.

| Evidence | Location |
|---|---|
| Owner agreement | `build/issue-540/readings-integration/owner-contract.json` |
| Draft completion inventory, predating final T10 acceptance/protocol integration | `build/issue-540/readings-integration/completion-evidence-draft-ecb7e09d.json` |
| Original native work bundle, including failed pair gate | `build/issue-540/basic-scroll-native/readings-v1-work/verify-87b90538c908de56096aa89e0ac6913e0eae55bb/` |
| Divider batch evidence | `build/issue-540/readings-integration/divider-batch-87b90538/attempt-1/` |
| T7 command streams | `build/issue-540/readings-integration/command-stream-87b90538/attempt-1/` |
| T10 accepted correspondence | `build/issue-540/readings-integration/context-stock-87b90538/attempt-1/` |
| T11 completed view/clip experiment | `build/issue-540/readings-integration/g8-view-clip-87b90538/attempt-1/` |
| T12 unsealed drafts only | `build/issue-540/readings-integration/g8-paint-context-87b90538/` |
| Frozen operator checks | `build/issue-540/readings-integration/operator-checks/ecb7e09d-context-stock-v1/` |
| Desktop R4 handoff | `build/issue-540/readings-integration/desktop-observations/ecb7e09d/handoff.json` |
| Desktop R4 receipt | `build/issue-540/readings-integration/desktop-observations/ecb7e09d/candidate-1/desktop-receipt.json` |
| Desktop stock build | `build/issue-540/readings-integration/desktop-stock/ecb7e09d/stock-build.json` |
| Actual application R5 | `build/issue-540/readings-integration/application/ecb7e09d-run-5/evidence.json` |

Selected SHA-256 identities:

| Artifact | SHA-256 |
|---|---|
| T7 decision | `e64707d1265d41131d62d2394920b834468d016ea0d723916f09998b3dd3369cf77d` |
| T10 decision | `0f8af5a2b4b505c2738ba2d2dc7f401a801fac967abc2edea011b3cb491e8d14` |
| T10 proof manifest | `d094f3c50010df5e9776ba686b6ac958aae9dabd0f2a0e0e523588aad1a39960` |
| T10 native patch | `2c24e6f36484f37088d15b30bb8fc59708a9b7658808f1c2fa4ff5515f74766b` |
| T10 source binding | `79e6393e52fdba0e8d1eb5e081ffc426ac99d5f263afed58c049f0e41ee801c8` |
| T11 decision | `da90cd8a04b94db159096bc81a582b0d4b4964577b3111706fbb0bed99476546` |
| T11 proof manifest | `08980d17aa5852a125104fd78b6fe9642050870b5f9555da32d454292f84a089` |
| Operator `real-check-2.json` | `6db8cfeb12e23e98dc635e4f63c1df958a977e3442abaa09b32a38dca686592a` |
| Application R5 evidence | `874507710cd01ec11d562c81d6ebf0dc251e2da4db28eb4779f7bc2d827103b5` |
| Current custom wheel | `9b17a4d09b082aed812d0cabdcd05cfb68af667c23759f902944a9b244351d4b` |

The operator directory also contains `pytest-2.xml`, style logs, and `input-2.sha256`. Do not replace failed first-attempt logs with the later successful records.

## 13. Known problems, limits, and paused obligations

| Item | Actual status at stop |
|---|---|
| Four disputed native pixels | Independent correspondence requirement closed by T10; original cross-mode mismatches still exist |
| Internal raster cause | Not identified; T11 excluded two bounded immediate-setting hypotheses |
| General unchanged-text pixel preservation | Not established; retained-pixel alternatives have rollback and contract costs |
| Optical fractional-motion stability | Not measured in a comparative direct-replay experiment or headset |
| T12 context isolation | Drafts only; no evidence of benefit or failure |
| Direct replay compute cost | Structural analysis only; no measured timing comparison |
| Whole VRAM / compositor copies | Not established by declared image payload or offline DXGI samples |
| Operator protocol code | Tested, uncommitted, awaiting independent code review |
| Packaging | No sealed combined `readings-v1` stage |
| Qualification | No final qualification sidecar |
| Combined rehearsal | Planned 12+5 offline children not executed as the final qualified rehearsal |
| Final acceptance | No fresh terminal completion audit of a final prepared candidate |
| Physical observations | Readability, motion, compositor behavior, and VRChat visibility remain `OWNER_NOT_OBSERVED` |
| First-empty aesthetic | Provisional no-effect choice, not a final owner selection |

Private packaging still contains old exact-comparison loops in `readings-v1-work/offline-cases.sh` and `stage-pinned.sh`. They have not been switched to the agreed maintained interface, `scripts.vr_caption_trial.compare_native_checks(stage, evidence_dir)`. The intended interface must preserve the packager's additional `revision` case and the five real Rust oracle groups. A diagnostic probe executable must never substitute for either shipped executable.

Known protected-document drift was not repaired because those files were not authorized for modification: README feature coverage; `docs/architecture.md` reading-service/dictionary ownership; `PRIVACY.md` optional dictionary-data retrieval; and `docs/cli.md` reading-dictionary operations. This handoff records the mismatch rather than modifying those protected documents.

## 14. Resumption map — conditional, not an instruction to execute

Only after a new owner instruction, the remaining preparation path would be:

1. Re-establish ownership and current source/artifact applicability without overwriting user changes. Preserve the stopped T12 drafts as unexecuted.
2. Independently review the frozen verification-protocol delta and its consumer/admission guarantees. Address actual findings, verify affected checks, and create a selective commit if authorized by the resumed workflow.
3. Connect both private packaging loops to the one maintained comparator. Keep historical failures and exact uncovered comparisons.
4. Seal the native stage with the actual production/trial binaries, assets, source binding, and complete accepted correspondence evidence.
5. Update the completion inventory and qualification sidecar. Retain still-applicable desktop/core/app evidence by input identity rather than gratuitously rerunning it.
6. Perform the planned final offline rehearsal, including admission, stop/reap behavior, repeats, and command-card preparation. This is not already done.
7. Obtain a fresh independent terminal completion-evidence audit at the final candidate. Keep all remaining physical observations explicit.
8. Present the one-wearing plan to the owner without starting SteamVR or a headset session without authorization.

T12 is not a prerequisite for accepting T10's baseline correspondence, and it is not automatically on the critical path to packaging. A later owner may choose to abandon that research. Adopting partial pixel retention, geometry realizations, direct replay, or a changed comparison guarantee would require a separate design/contract decision and appropriate evidence.

## 15. Bottom line

The integration has substantial verified desktop, application, core, and native evidence. The memory-heavy earlier design has been replaced by a much smaller declared three-image payload. The disputed native images have valid independent context-matched references; they were not waived or made artificially equal.

What is not finished is the reviewed and sealed combined experiment package, its final rehearsal and completion audit, and all wearer/compositor observations. Pixel-stability research has not produced an adopted improvement. T11 is a completed negative result; T12 is only stopped authoring. All further execution is paused by the owner.
