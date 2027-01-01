# Speech recognition benchmark

Decoding a fixed clip, keeping up with conversation and publishing a caption are different measurements. Use the [running app](../../docs/verification.md#choosing-an-observation) for the last one.

## Choose the comparison

From the repository root, `uv run --locked python benchmarks/asr/run.py --help` lists the runs. The [model registry](models.json) includes historical baselines and candidates, not just product options. The default executable is the [release core](../../docs/verification.md#running-from-source); `--core` selects another build. Match its [ASR worker](../../scripts/ci/build-asr-worker-release.ps1) or [Kanaria and TinyASR worker](../../scripts/ci/build-transducer-asr-worker-release.ps1), native libraries and models.

| Question | Evidence |
| --- | --- |
| Can the recognizer decode the same clips? | `primary` measures a resident model. Keep startup separate. A benchmark-only worker is not a shipped runtime. |
| What happens at conversation speed? | `replay` includes cutting and delivery deadlines. Playing one window through both channels is not independent two-source capture. |
| Which words form one line? | [Long input](app_pipeline.py) exercises the core's turn grouping, not translation, devices or output. |
| Do vocabulary hints help? | Compare the [term suite](terms.py) and side effects separately from the no-hint baseline. |

Run candidates serially on the same machine. Keep the actual runtime, device, model and input identities with the results. Rebaseline when an engine changes. Compare noise variants with their own clean parents; keep non-speech controls separate. Count failures and blanks in accuracy and report missing timings.

## Frozen inputs

[Sources and revisions](inputs/sources.json) identify the corpora. EdAcc (EN) is CC BY-SA 4.0, SaSLaW (JA) CC BY-NC 4.0, and ASR-KCSC (KO) and MagicData-RAMC (ZH) CC BY-NC-ND 4.0. Observe the source terms. Keep KO/ZH derivatives local for noncommercial academic evaluation. Do not redistribute audio, reference excerpts or weights.

[Preparation](prepare.py) reproduces frozen selections. `--freeze` changes definitions; `--check-only` still writes a preparation report, so use a fresh report directory. Keep the [Japanese selection](inputs/selection-ja.json) and [exposure audit](inputs/exposure-audit-ja.json) with the inputs. Report the original 120, additional 80 and combined set separately. No disclosed exposure does not rule out training overlap.

### Prepared application input

`prepare.py --application-inputs` derives or checks an inventory from frozen inputs. It does not launch the app. Supply the selected audio at the app's capture boundary to follow a known utterance through recognition and publication.

## Scoring and cost

[Literal scores](score.py) do not establish meaning. Freeze the [judge protocol](judge/) and confirm the provider before [inference](judge.py). Keep incomplete judgments and failures visible. Do not overwrite earlier rounds or publish private inputs. Stop and ask the owner before judge spend exceeds US$25.
