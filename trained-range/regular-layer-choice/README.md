# Regular layer choice

When a regular Llama is looped by repeating some of its layers, does the choice of layers decide whether it keeps its answers?

The regular 16-layer Llama and Recurrent Llama 4 share the Llama-3.2-1B parent and the same math training data. [layer_choice.py](layer_choice.py) runs the regular model's layers in order and repeats one contiguous slice right after its first use. [design.py](design.py) freezes five slices: layers 7 to 12 (the middle six), 15 to 16, 11 to 16, 9 alone and 9 to 10. The sixth rule runs Recurrent Llama 4's own six-layer core. Each rule runs at 1 to 128 passes and at depths that match the middle six's extra layer calls, up to 762 extra calls. Two panels are scored. `ranked` has 320 digit prompts scored by the highest of the ten digit logits. `written` has 80 of those prompts with eight greedy tokens, scored by their leading answer, plus eight plain-language questions such as the capital of France.

The post's figure `59_llama_depth.png` is drawn by `figures/post-figures/figures.py` from the `written` panel of [estimates.csv](estimates.csv), rules `llama4` and `middle6`. The post's statement that the four other regular slices also reached 0 of 80 by 762 extra calls comes from the same file. The preregistered test of whether any regular slice keeps its answers like the recurrent model ruled out all five ([summary.json](summary.json), `decision`). The post's figure `60_regular_passes.png` illustrates the middle-six rule.

The regular checkpoint is pinned to `004e96ace360c1a37c08f4555227136e845087b3` and Recurrent Llama 4 to `c466903f9ab35d827438d6a3fffcca95c47a5c1e`. The run used two Tesla T4 GPUs on Kaggle in FP16 with Transformers 4.55.0.

The design and predictions were written in [PREREGISTRATION.md](PREREGISTRATION.md) before measurement. Its session names and references to earlier result write-ups point into the original working tree and do not resolve here.

## Files

- `design.py`, the six rules, the pass grid and the matched extra-call budgets
- `layer_choice.py`, runs each rule on the pinned checkpoints
- `worker.py`, measures one rule on one T4, with precision checks against native forwards
- `launch.py`, runs the six rules across two T4s and packs the results archive
- `prepare.py`, `build.py`, `regular-layer-choice.ipynb`, `kernel-metadata.json`, freeze the prompts and write the Kaggle notebook
- `audit.py`, rebuilds every CSV and `summary.json` from the results archive
- `figures.py`, draws `layer-choice.png`, `by-passes.png` and `by-task.png`
- `estimates.csv`, correct counts, kept, gained and lost answers by panel, rule, depth, seed and task
- `paired-survival.csv`, the preregistered retention gaps against the recurrent model with 99% intervals
- `plain-completions.csv`, the literal completions of the eight plain-language questions
- `archive-replay.csv`, the cross-check against the two earlier runs on shared prompts and depths
- `exploratory-location.csv`, comparisons between slices that were not part of the preregistered test
- `summary.json`, run record, precision checks, the France completions and the decision for each rule

## Run

```sh
python prepare.py                              # checks the frozen prompt bytes
python build.py                                # writes regular-layer-choice.ipynb
python launch.py                               # inside the notebook; calls worker.py RULE RAW per rule
python audit.py regular-layer-choice-results.zip --out .
python figures.py .
```

These scripts read sibling folders by their old relative paths. `prepare.py`, `build.py` and `audit.py` read `../trained-depth-sweep/` (an earlier Llama depth sweep whose prompts and adapter `mcleish.py` this run reuses) and `../sibling-completions/` (the earlier completion panel, its worker and its scorer). Both resolve here, to [trained-range/trained-depth-sweep](../trained-depth-sweep/) and [trained-range/sibling-completions](../sibling-completions/). `figures.py` loads its fonts from `../sibling-completions/figures.py`. `build.py` also checks `../build_notebook.py` by hash, which now lives at [../../common/build_notebook.py](../../common/build_notebook.py). The CSVs, `summary.json` and the figures in this folder are the saved outputs.

## Not included

- `regular-layer-choice-results.zip` (about 30 MB), the Kaggle output with the raw rows, logits and logs. It stays out because of its size.
- `kaggle-version-1.jpg`, a screenshot of the Kaggle run.
