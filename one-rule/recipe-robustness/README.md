# Recipe robustness

Does the training recipe change what extra loops do at test time, on mazes and on binary addition?

Five recipes train from scratch on 9×9 mazes and on 8-bit binary sums, for twelve seeds (1729 to 1740): fixed 4 loops, fixed 5 loops, random 2 to 8 loops with a loss after every pair, an eight-layer regular stack, and a 32-layer regular stack. Every fit is tested at 4, 5, 8 and 16 pairs, which is 8, 10, 16 and 32 block calls. The regular eight-layer stack reaches those depths by calling its fifth layer again before its last three. The 32-layer stack runs only its native depth. Mazes are tested at 9×9, 17×17 and 25×25, with path F1 and exact solves. Sums are tested at 8 and 24 bits, with a controlled carry distance, and must match every bit. [carry.py](carry.py) builds the sums and [carry_model.py](carry_model.py) is the addition model.

The post cites no number from this folder directly. Its eight-layer regular and looped fits are the baseline for [tying-dial](../tying-dial/), which matched their inputs and weights for its post hoc `w1-repeat.json`. [repeat-control](../repeat-control/) and tying-dial run this folder's `run.py`, `worker.py`, `carry.py` and `carry_model.py` as `w1_run.py`, `w1_worker.py` and the same names.

The run used two Tesla T4 GPUs on Kaggle. The maze generator and model come from [one-rule/maze](../maze/) at commit `7decdbc685f366453c4ad3665472a4d3ae08d4b9` of the original working tree, and the training schedule helper `fit_recipe.py` from [one-rule/maze-recipes](../maze-recipes/). The full results archive is checked by `recipe-robustness-results.zip.sha256`.

The design and predictions were written in [PREREGISTRATION.md](PREREGISTRATION.md) before measurement. Its session names and references to earlier result write-ups point into the original working tree and do not resolve here.

## Files

- `carry.py`, `carry_model.py`, the addition data and model
- `worker.py`, trains and measures one task, recipe and seed
- `run.py`, runs all fits on two T4s and packs the results archive
- `build_notebook.py`, `recipe-robustness.ipynb`, the Kaggle notebook and its builder
- `audit.py`, recomputes `summary.json` from the results archive without running a model
- `figure.py`, draws `recipe-robustness.png`, `paired-seed-effects.png` and `larger-instances.png`
- `summary.json`, the audited scores, paired contrasts and bootstrap intervals

## Run

```sh
python audit.py recipe-robustness-results.zip --out summary.json
python figure.py summary.json .
```

`figure.py` needs only `summary.json` and runs here. `audit.py` needs the results archive, which is not included, and checks the archived sources with `git show` at `experiments/loop-transformer/...` paths of the original working tree, set by `--repo`. `audit.py --wave1` also reads `maze-film/evidence/maze-film-results-slim.zip` from that tree. The slim archive is left out of [one-rule/maze-film](../maze-film/) because of its size. `build_notebook.py --source-commit SHA` reads its sources from the same Git paths, so it does not run in this repository. `worker.py` imports `data.py` and `train.py` from the maze folder and `fit_recipe.py`, which the notebook unpacks beside it.

Not included: `recipe-robustness-results.zip` (86 MB, size) and the Kaggle version screenshot `kaggle-version-2.jpg`.
