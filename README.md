# AST Audio Classification Pipeline

DIMER-oriented Audio Spectrogram Transformer pipeline with both pinned AudioSet inference and bounded classifier-head adaptation. The standalone tutorial turns the pretrained representation into a three-class acoustic-ecology classifier entirely inside one Python 3.12 runtime.

## Upstream alignment

- Model: `MIT/ast-finetuned-audioset-10-10-0.4593`
- Revision: `f826b80d28226b62986cc218e5cec390b1096902`
- Upstream weight license: BSD-3-Clause
- Base task: multi-label AudioSet classification over 527 labels using independent sigmoid scores
- Tutorial adaptation: single-label `geophony` / `biophony` / `anthrophony` classification with a seeded three-class head and frozen AST backbone

## Quick start

```python
from ast_audio_classification_pipeline import (
    ADAPT_CLASSES,
    ASTAudioClassificationPipeline,
    split_dataset,
    synthetic_audio_dataset,
)

records = synthetic_audio_dataset(n_samples=24, seed=42)
train_records, val_records = split_dataset(records, val_fraction=0.25, seed=42)

pipe = ASTAudioClassificationPipeline.from_pretrained()  # verifies weights first
pipe.rehead(ADAPT_CLASSES, seed=42)
pipe.freeze_backbone()
history = pipe.finetune(
    train_records,
    val_records,
    epochs=5,
    batch_size=4,
    learning_rate=1e-3,
    seed=42,
)
report = pipe.evaluate(val_records)
pipe.save_artifact("outputs/ast-audio-adapter-v2.safetensors")
```

The default sample has 24 generated clips and a deterministic stratified 18/6 train/validation split. Frozen backbone features are cached once; AdamW updates only the 3,843-parameter classifier head. `evaluate()` reports accuracy, macro-F1, per-class metrics, a confusion matrix, and the delta from the majority-class baseline.

The generated dataset uses the owner-namespaced representation `io.github.kurtvalcorza.dataset.audio.waveform-classification.v1`. It is a transparent tutorial fixture, not a real acoustic-ecology benchmark. The optional notebook BYOD path accepts one bounded ZIP with exactly `geophony/`, `biophony/`, and `anthrophony/` top-level directories and at least two 16 kHz PCM WAV files per class.

## Base inference contract

Before re-heading, `predict()` takes a 1-D float array in `[-1, 1]` plus its source sample rate and returns ranked independent sigmoid scores over the 527 AudioSet labels. Non-16 kHz input is resampled. Only the first 10.24 seconds reach the model, clips longer than 120 seconds are rejected, and truncation is reported explicitly. Because the repository has no AudioSet-labelled evaluation corpus, `evaluation_report()` for this base path remains `not-measurable`.

After re-heading, predictions are a softmax distribution over the ordered target vocabulary. The saved `org.valcorza.ast-audio.adapter.v2` artifact (format 2.0) is a `safetensors` file: its tensors are only the classifier state dict, and the target classes, adaptation settings, and exact base-model lineage are plain JSON in one header metadata field (`dimer_artifact`, sorted keys, so repeated saves are byte-identical). A fresh load reconstructs the pinned base model and reads the artifact with `safetensors` only; no pickle is written or read. The earlier `torch.save` format 1.0 (`.pt`) was never released and is no longer loaded.

## Weights layout

```text
weights/ast-audioset/
  README.md  config.json  model.safetensors  preprocessor_config.json  dimer-base-manifest.json
```

`from_pretrained()` verifies the size and SHA-256 of every manifest entry and loads the local snapshot with `local_files_only=True`. Without a verified snapshot it raises unless `allow_download=True`, which fetches the immutable revision above. See `docs/WEIGHTS.md`.

## Tests

```text
pip install -e . --no-deps
pytest -q
python tools/build_notebook.py --check
python tools/validate_release_assets.py
ruff check src tests tools
```

The unit suite is offline and uses injected or tiny models. A separate local CPU check of the real pinned model is recorded in the model card, and the qualifying clean-runtime Kaggle run is retained under `docs/verification/2026-09-16-kaggle-t4/`.

## Tutorial

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kurtvalcorza/ast-audio-classification-pipeline/blob/main/tutorials/ast_audio_classification_colab.ipynb)

`tutorials/ast_audio_classification_colab.ipynb` declares the `E2E` profile and `GUIDED` mode under DIMER Notebook Specification 2.2 and is a generated standalone carrier. It installs nothing into the notebook kernel: a pinned `uv` builds an isolated Python 3.12.12 environment from the hash-locked `tutorials/requirements-colab.lock.txt`, and each stage of the carried `tools/tutorial_stages.py` runs there in its own process, so no runtime restart is needed. The stages verify and demonstrate the unchanged base model, build and validate the dataset (refusing duplicate clips), split, re-head, freeze, measure baselines, adapt and export the adapter, evaluate and predict an unseen clip in a fresh process, reload in another fresh process and check numerical parity, and export provenance. It runs on a Linux x86_64 runtime (Colab, Kaggle), on CPU or CUDA. Edit `tools/notebook_template.py`, `tools/tutorial_stages.py` or the package modules, then regenerate with `python tools/build_notebook.py`; do not hand-edit the notebook.

## Release status

**Candidate.** The standalone `E2E` tutorial's current blob is `4e6844ee` (branch `deps/transformers-5.20.2` at `ef568d6`, regenerated for the transformers 5.20.2 / huggingface-hub 1.32.0 lock; not yet on `main`). Its default path passed on a hosted Colab Tesla T4 on 2026-12-08 (Colab CLI 0.8.0 `colab exec -f`, not a browser `Run all`; 15/15 code cells, one pass, no restart, 0 errors, 175.4 s), and every printed metric line equals the 2026-11-02 run of `59ca8be8` under transformers 4.57.6. No DAT20 refusal run was made on it. The workshop notebook's current blob `4736e930` (same commit) passed its default path on a hosted Colab Tesla T4 the same day (11/11 code cells, 0 errors, 271.4 s), every reported figure equal to the 2026-10-24 run of `87dd973d`. The blobs `7fc96293` and `369cb067` at `main` `779da88` (filelock 4.3.3 regeneration) have no hosted run. Remaining gates: REL12 (an accepted hosted BYOD input) and REL2 (a browser run of the interactive journeys). See `docs/release-verification.md`.

History (REL14): the blob `59ca8be8` (main `7e84421`, lock-file upgrades of PRs #15 and #16) passed on a hosted Colab T4 on 2026-11-02: the default path (15/15 code cells, one pass, no restart, 0 errors) and a scripted DAT20 refusal (one `Refused:` line, no traceback). Blob `4e12345e` (a refused BYOD input shows one `Refused: <file>: <reason>` line, DAT19/DAT20) was the current blob on 2026-10-26, when it passed the same two runs; those runs are history (REL14). The hosted runs of the previous blob `25c97147` (2026-10-24: the default path and the `RUN_ACTIVITY = True` activity, each 15/15 code cells, one pass, no restart, 0 errors) are history (REL14). Remaining gates: REL12 (an accepted hosted BYOD input) and REL2 (a browser run of the interactive journeys). The workshop notebook's current blob `369cb067` (lock upgrades `0ea1e3d` and `e7e9a52`) has no hosted run yet, so its run gate is open as well; its 2026-10-24 run of blob `87dd973d` is history (REL14). The earlier Kaggle Tesla T4 runs of notebook blob `0be7254` completed 16/16 cells only after a dependency-install restart (2 passes), so they are not one-pass `Run all` evidence. Promotion remains a separate evidence-review decision. See `docs/release-verification.md`.

## Licensing

Repository code is Apache-2.0 (`LICENSE`). The upstream weights are BSD-3-Clause; see `docs/WEIGHTS.md` and `MODEL_CARD.md`.

## AI Assistance Disclosure

This repository's code and documentation were developed with generative AI assistance under maintainer direction. The maintainer remains responsible for review, validation, and release decisions; AI assistance is not independent verification or provider endorsement.
