# Maze film

Does the looped maze model ever learn a step it can repeat, and lose it later in training?

Sixteen pairs of maze models train from scratch, seeds 1729 to 1744. In each pair the looped model calls one pair of blocks four times and the regular model runs eight blocks, on the same ordered 9×9 boards, with one loss after eight block calls. Weights are saved at initialization and every 300 of 3,600 updates, 13 snapshots per fit. At every snapshot [runner.py](runner.py) runs the looped model at 1 to 16 loops on 128 held-out 17×17 mazes, and the regular model at eight blocks and with layer five repeated. [diagnostics.py](diagnostics.py) adds linear path readers after each regular layer and per-loop gradient contributions. One snapshot, update 3000, was chosen on 64 separate selection mazes by the best 16-loop path F1.

At the final snapshot the looped model's mean path F1 on 17×17 mazes rose from 0.790 at 4 loops to 0.816 at 5, then fell to 0.698 at 16 (`evidence/audit.json`, `means`). The chosen earlier snapshot scored 0.001 lower than the final one at 16 loops, paired 95% interval −0.027 to +0.024 (`intervals`). Stopping training earlier did not keep the long runs any better.

The post cites no number from this folder directly. [did-not-hold/contrast-figures](../../did-not-hold/contrast-figures/) took the looped model's 0.092 path F1 loss from 4 to 16 loops for its `extra-depth.png` from this run's slim archive, and [did-not-hold/loop-words](../../did-not-hold/loop-words/) reads that archive for optional context.

The run used two Tesla T4 GPUs on Kaggle. The maze generator and model are `data.py` and `train.py` from [one-rule/maze](../maze/) at commit `7decdbc685f366453c4ad3665472a4d3ae08d4b9` of the original working tree.

The design and predictions were written in [PREREGISTRATION.md](PREREGISTRATION.md) before measurement. Its session names and references to earlier result write-ups point into the original working tree and do not resolve here.

## Files

- `runner.py`, trains and evaluates the paired fits on two T4s and packs the results archive
- `diagnostics.py`, path readers and gradient contributions on each snapshot
- `build_notebook.py`, `maze-film.ipynb`, the Kaggle notebook and its builder
- `audit.py`, recomputes `evidence/audit.json` and `evidence/per-seed-intervals.csv` from the results archive
- `figures.py`, draws `training-film.png`, `seed-tiles.png`, `layer-probes.png`, `gradient-film.png` and `first-marks.png` into `evidence/`
- `evidence/audit.json`, `evidence/per-seed-intervals.csv`, the audited means, contrasts and per-seed intervals

## Run

```sh
python audit.py maze-film-results.zip evidence/
python figures.py evidence/audit.json evidence/
```

`figures.py` needs only NumPy and Pillow and runs here. `audit.py` needs the results archive, which is not included, and checks the archived sources with `git show` against `experiments/loop-transformer/maze/` and `experiments/loop-transformer/maze-film/` of the original working tree. `build_notebook.py STUDY_REVISION` reads its sources from the same Git paths, so it does not run in this repository. `runner.py` and `diagnostics.py` import `data.py` and `train.py`, which the notebook unpacks beside them.

Not included: `evidence/maze-film-results-slim.zip` (36 MB, size) and the Kaggle version screenshot `evidence/kaggle-version-1.jpg`.
