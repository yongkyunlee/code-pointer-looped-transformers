# Maze training recipes

Does training a looped maze model at several depths, or with a loss after every loop, keep its path when it runs past the trained depth?

The looped and regular models, mazes and optimizer come from [maze](../maze/). Nine recipes train from scratch on the same 9×9 stream in each of three seeds (1729 to 1731): fixed 4, 5, 9 and 16 loops, random 2 to 8 loops with a final loss or a loss after every loop, random 2 to 16 loops with gradients through the last four, and regular stacks of 8 and 32 layers. `measure.py` reads each looped model after 1, 2, 4, 8, 16 and 32 loops on the same 128 held-out 17×17 mazes as the maze run, and fits a frozen frontier reader. Fixed 4 repeats the maze run's training and matched its path F1, 0.803 at 4 loops and 0.596 at 16. With a loss after every loop the drop shrank to 0.795 and 0.778.

The post does not cite this folder directly. It is the follow-up behind the maze section's point that a target only at the final answer lets extra loops erase the path. `LARGE_FOLLOWUP.md` and `large_followup.py` add 33×33 and 65×65 boards for six recipes, specified after the 17×17 results.

The run ran on Kaggle with two T4 GPUs. The maze run's sources are pinned at commit `7decdbc685f366453c4ad3665472a4d3ae08d4b9` of the original working tree.

The design and predictions were written in PREREGISTRATION.md before measurement. Its session names and references to earlier result write-ups point into the original working tree and do not resolve here.

## Files

- `fit_recipe.py`, one recipe fit, reusing the maze run's `train.py` and `data.py`
- `measure.py`, path scores and the frontier reader
- `run.py`, the Kaggle driver for all 27 fits
- `large_followup.py`, the 33×33 and 65×65 evaluation of saved checkpoints
- `build_notebook.py`, `maze-recipes.ipynb`, the Kaggle notebook and its builder
- `audit.py`, rebuilds `summary.json` from the results archives
- `figure.py`, draws `maze-recipes.png` from `summary.json`
- `build_explorer.py`, `demo-input.json`, `maze-recipes-explorer.html`, the offline explorer page
- `summary.json`, every recipe, seed and depth with intervals
- `maze-recipes-large-results.zip`, the larger-board results

## Run

```sh
python figure.py summary.json maze-recipes.png
python audit.py maze-recipes-results.zip --large-evidence maze-recipes-large-results.zip --out summary.json
python build_explorer.py maze-recipes-results.zip
```

`figure.py` needs only `summary.json` and Pillow. `audit.py` and `build_explorer.py` need the main results archive, which is not included, and they check archived sources with `git show` against `experiments/loop-transformer/...` paths of the original working tree. `build_notebook.py` also reads its sources with `git show` from those paths, so it does not run in this repository.

`audit.py` imports `../maze/data.py` and reads `../maze/evidence/maze-results.zip`. Both resolve to `one-rule/maze/` here.

Not included: `maze-recipes-results.zip` (23 MB, size) and the Kaggle version screenshots `kaggle-version-1.jpg` and `kaggle-version-2.jpg`.
