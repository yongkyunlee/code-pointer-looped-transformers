# Trained depth sweep

Do Llama checkpoints trained at a higher mean loop count keep gaining accuracy at more passes, and what happens when the regular sibling repeats its middle layers?

[corpus.py](corpus.py) generates 320 digit questions, 80 for each prompt seed (101, 202, 303, 404), split evenly across arithmetic, lookup, sorting and indexing. Every checkpoint gets the same raw text ending in an equals sign. The primary score takes the highest of the ten digit logits. The four Recurrent Llama checkpoints (target means 4, 8, 16 and 32) and Huginn run 1 to 128 passes. The regular sibling runs its layers 7 to 12 once per pass between its first six and last four layers, through [mcleish.py](mcleish.py). The four Ouro checkpoints in [contrasts.py](contrasts.py) stop at 32 loops. From 1 to 8 passes, the mean-4 Llama's accuracy change minus the regular model's change was 52.8 percentage points, paired 95% interval 45.3 to 60.3 (`summary.json`, `mean4_minus_regular_change`).

The post cites no number from this folder directly. Its prompts and adapter feed later folders: [sibling-completions](../sibling-completions/) and [regular-layer-choice](../regular-layer-choice/), which backs `59_llama_depth.png`, take their digit questions from this run's corpus and reuse `mcleish.py`. [did-not-hold/exposure-ledger](../../did-not-hold/exposure-ledger/) and [methods/mac-setup](../../methods/mac-setup/) read its results archive.

The ten checkpoints are pinned by Hugging Face revision in PREREGISTRATION.md and `mcleish.py`. The run used two Tesla T4 GPUs on Kaggle.

The design and predictions were written in [PREREGISTRATION.md](PREREGISTRATION.md) before measurement. Its session names and references to earlier result write-ups point into the original working tree and do not resolve here.

## Files

- `corpus.py`, the 320 digit questions, with no model dependency
- `mcleish.py`, the pinned Recurrent Llama and regular-sibling loaders and the layer-repeat path
- `contrasts.py`, the pinned Ouro and Huginn runs
- `worker.py`, measures one checkpoint on one T4 and writes per-prompt rows
- `launch.py`, runs the ten checkpoints across two T4s and packs the results archive
- `build.py`, packs the sources into `trained-depth-sweep.ipynb`
- `audit.py`, rescores the raw rows and writes `summary.json`
- `figures.py`, draws `sibling-depth-curves.png`, `released-depth-curves.png` and `sibling-tasks.png`
- `trained-depth-sweep-results.zip`, the raw logit rows, logs and the source that ran
- `summary.json`, per-model depth curves and the preregistered contrasts with bootstrap intervals

## Run

```sh
unzip trained-depth-sweep-results.zip -d results
python audit.py results/raw --out summary.json
python figures.py summary.json --out .
```

`audit.py` checks the sources against `results/source/`, beside the raw rows. To measure again, run `trained-depth-sweep.ipynb` on Kaggle with two T4 GPUs and Internet enabled. It runs `launch.py`, which writes `/kaggle/working/trained-depth-sweep-results.zip`.

`build.py` imports `build_notebook.py` from the parent folder. That helper is now at [common/build_notebook.py](../../common/build_notebook.py).

Not included: `kaggle-version-3.jpg`, a Kaggle screenshot.
