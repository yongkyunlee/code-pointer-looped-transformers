# Sibling completions

When Recurrent Llama 4 and its regular sibling write freely at more passes, do they still write the right answer?

[trained-depth-sweep](../trained-depth-sweep/) scored which of ten digits each model ranked highest. Here both models write up to eight greedy tokens over the whole vocabulary at 1, 2, 8, 32 and 128 passes, with no forced digit. Each extra pass runs Recurrent Llama 4's six-layer core again, or the regular model's layers 7 to 12 again. [prepare.py](prepare.py) freezes the 88 prompts in [prompts.jsonl](prompts.jsonl): 80 digit questions from the depth sweep, 20 each of arithmetic, lookup, sorting and indexing, plus eight plain-language questions such as the capital of France. A completion counts as correct when its opening, after leading whitespace, is the expected answer. On the 80 digit questions, Recurrent Llama 4 wrote 55 correct openings at 1 pass and 48 at 8, 32 and 128. The regular model went from 54 to 12 at 8 passes and 0 at 32 and 128 (`summary.json`, `panels`).

The post cites no number from this folder directly. [regular-layer-choice](../regular-layer-choice/), which backs `59_llama_depth.png`, reuses its prompts, worker and scorer for the `written` panel. `figures/post-figures/primer_figures.py` draws `12_completion_panel.png` from `summary.json`; the post does not show it.

Recurrent Llama 4 is pinned to `c466903f9ab35d827438d6a3fffcca95c47a5c1e` and the regular model to `004e96ace360c1a37c08f4555227136e845087b3`. The run used two Tesla T4 GPUs on Kaggle in FP16.

The design and predictions were written in [PREREGISTRATION.md](PREREGISTRATION.md) before measurement. Its session names and references to earlier result write-ups point into the original working tree and do not resolve here.

## Files

- `prepare.py`, picks the 80 digit questions from the depth sweep's corpus and adds the plain-language questions
- `worker.py`, greedy generation for one checkpoint on one T4, with native-logit checks
- `launch.py`, runs both workers on two T4s and packs the rows, environment and source
- `build.py`, packs the sources and the depth sweep's adapter `mcleish.py` into `sibling-completions.ipynb`
- `sibling-completions.ipynb`, `kernel-metadata.json`, the private Kaggle notebook that ran
- `audit.py`, rescores the archive and writes `summary.json`
- `figures.py`, draws `completion-panel.png`, `scoring-by-depth.png` and `paired-changes.png` from `summary.json`
- `sibling-completions-results.zip`, the generated token IDs and text, logs and the source that ran
- `summary.json`, the audited counts with bootstrap intervals

## Run

```sh
python audit.py sibling-completions-results.zip --out summary.json
python figures.py summary.json --out .
```

To generate again, run `sibling-completions.ipynb` on Kaggle with two T4 GPUs and Internet enabled. It runs `launch.py`, which writes `/kaggle/working/sibling-completions-results.zip`.

Some scripts read sibling folders by their old relative paths. `prepare.py` and `audit.py` read `../trained-depth-sweep/trained-depth-sweep-results.zip`, which resolves to [trained-range/trained-depth-sweep](../trained-depth-sweep/) here. `build.py --loop-root DIR` expects `DIR/build_notebook.py` and `DIR/trained-depth-sweep/mcleish.py` in one folder. Here the first is [common/build_notebook.py](../../common/build_notebook.py) and the second is in [trained-range/trained-depth-sweep](../trained-depth-sweep/).

Not included: `kaggle-version-1.jpg`, a Kaggle screenshot.
