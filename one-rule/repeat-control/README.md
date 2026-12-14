# Repeat control

When a regular stack runs 32 block calls instead of 8, does it keep its score better if it repeats its last pair, its middle pair, or a middle pair it was trained to repeat?

Four schedules reach 32 block calls on 17×17 mazes and 24-bit addition. A fully looped model repeats its one pair. A six-block stack trained with its middle pair run twice repeats that pair 14 times. One single-pass eight-block checkpoint is extended two ways, by repeating blocks 3 and 4 or blocks 7 and 8. Eight seeds (1729 to 1736) share embeddings, heads, starting block weights and ordered batches. Only the six-block model trains here. The other checkpoints come from an earlier weight-tying run.

This folder backs the post's sentence on which layers repeat. Over 8 to 32 calls on mazes, the single-pass stack kept 82.8% of its path F1 when it repeated its last pair and 17.2% when it repeated its middle pair. The fully looped model kept 76.2%. The post has no figure from this folder.

The run ran on Kaggle with two T4 GPUs.

The design and predictions were written in PREREGISTRATION.md before measurement. Its session names and references to earlier result write-ups point into the original working tree and do not resolve here.

## Files

- `worker.py`, trains the middle-repeat model or evaluates one earlier checkpoint
- `run.py`, the Kaggle driver for 16 fits and 32 evaluations
- `control_data.py`, verifies the earlier weight-tying checkpoints
- `build_notebook.py`, `repeat-control.ipynb`, the Kaggle notebook and its builder
- `audit.py`, rebuilds `summary.json` and `per-seed.csv` from the results archive on the CPU
- `figures.py`, draws `repeat-control.png` and `harder-panels.png`
- `summary.json`, `per-seed.csv`, scores at 8 and 32 calls with paired intervals per seed
- `repeat-control-results.zip.sha256`, the checksum of the results archive

## Run

```sh
python audit.py repeat-control-results.zip --out summary.json
python figures.py summary.json --out .
```

`audit.py` does not run in this repository as is. It needs the results archive, which is not included, and `../tying-dial/tying-dial-results.zip`, which is left out of [one-rule/tying-dial](../tying-dial) because of its size. It also checks sources with `git show` against `experiments/loop-transformer/...` paths of the original working tree. `figures.py` loads `../tying-dial/figures.py`, which resolves to [one-rule/tying-dial](../tying-dial). `build_notebook.py` and `run.py` also read `../tying-dial/` and the `recipe-robustness` sources, now in [one-rule/recipe-robustness](../recipe-robustness). `summary.json` and `per-seed.csv` hold the measured numbers.

Not included: `repeat-control-results.zip` (26 MB, size) and the Kaggle version screenshot `kaggle-version-1.jpg`.
