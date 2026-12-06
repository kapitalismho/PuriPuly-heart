# CPU ASR benchmarks

Use this benchmark to separate two questions: **how well a resident CPU recognizer decodes known audio**, and **what happens when the same kind of speech arrives at conversation pace**. Both use frozen inputs; neither includes translation or the time until a caption becomes visible.

## Workspace

- [models.json](models.json) selects candidates and execution settings. A registered model uses the application's catalog, integrity checks, and decoder; a new implementation can enter through an [adapter](adapters.py).
- [inputs/](inputs/) pins audio and independent references. The local `data/`, `models/`, and `results/` directories hold the materialized corpus, weights, and evidence rather than tracked benchmark definitions.

## Prepare data

Reuse existing audio or run [prepare.py](prepare.py) from the repository root. PyArrow is preparation-only:

```powershell
uv run --no-sync --with pyarrow==23.0.1 python benchmarks/asr/prepare.py --language all
```

`--offline` requires cached pinned sources. `--check-only` validates existing inputs without downloading or rendering, but still writes `benchmarks/asr/data-preparation.json`; preserve any previous preparation evidence before invoking it.

## Run

Run [run.py](run.py) in the locked project environment with a [staged ASR worker](../../.github/CONTRIBUTING.md#native-asr-worker-builds). Keep its DLLs and inventory together. The default is `build/asr_worker/PuriPulyHeartASRWorker.exe`; `--worker` selects another build.

```powershell
uv run --locked python benchmarks/asr/run.py --mode download --model granite --source hf_mirror
uv run --locked python benchmarks/asr/run.py --mode smoke --model granite --language en
uv run --locked python benchmarks/asr/run.py --mode primary --model granite --language en
uv run --locked python benchmarks/asr/run.py --mode replay --model granite --language en
uv run --locked python benchmarks/asr/score.py
```

Choose `smoke` to establish that the worker and model can decode, `primary` for preloaded PCM, or `replay` to include pacing through the Self endpoint and queue. `download` fills the local model directory; `--app-model-root` can reuse installed models. Use a model/language pair from the catalog (for example `sherpa-ja`/`ja`).

## Interpret and extend

Compare candidates serially on the same audio, references, and thread settings. The standard profile is CPU, resident model, batch one, two requested inference threads. [score.py](score.py) regenerates `results/summary.json` without running inference. Empty or failed speech still counts toward pooled WER (English) or CER (Japanese); comparing only successful clips would favor a model that dropped hard cases.

The English AMI IHM data (AMI Consortium, Carletta et al., 2005) is CC-BY-4.0; IBM lists AMI among its training sources, with unknown exact overlap. Japanese IngCrowd data (IngCrowd Inc. / 株式会社イングクラウド) is unsplit and CC-BY-NC-4.0 (noncommercial). Adding a language requires frozen manifests and audio (`--inputs`, `--data-root`), not just a different model name.

## Retired native-Soniox experiment

The [frozen #373 report](https://github.com/kapitalismho/PuriPuly-heart/blob/d27e1bc555c4925a2f3d3cbe4a00ec1b7a101055/benchmarks/asr/issue373-results.md) and [labels](https://github.com/kapitalismho/PuriPuly-heart/blob/d27e1bc555c4925a2f3d3cbe4a00ec1b7a101055/benchmarks/asr/issue373-references.json) describe the retired native-Soniox speaker experiment, not commands in this CPU benchmark. The [preservation record](../../docs/workspace-cleanup.md) distinguishes its archived inputs from the separate [#441 investigation](https://github.com/kapitalismho/PuriPuly-heart/issues/441).
