# Life fair

When every regular layer and every loop gets a training target, how long does each model keep producing the next correct Life board?

[evaluate.py](evaluate.py) reruns eight archived checkpoints from [life-loop](../life-loop/) in CPU FP32 without further training: seeds 17, 29, 43 and 71 of the looped and regular arms that had a target at every step. All models start from the same glider, blinker and 64 random boards and run 32 generations. The regular model reads out after each of its eight layers. From generation 9 on it repeats its eighth layer on the carried state, and the looped model keeps looping. A board counts as exact only when all 256 cells match the true Life rule.

This backs the post's Life comparison: the looped model kept the boards exact through the trained 8 generations, while the regular model broke after a few (`26_life_fair.gif`, a copy of `life-fair.gif` without its header).

The checkpoint archive is pinned by its SHA-256 and by commit `1f9c7d507246bf8fec5a239eb03bc19e3700b270` of the original working tree. The model code is `life-loop/train.py` and `measure.py` at `24a3843f379f525211beb8c75cfe9a063277cae2`.

The design and predictions were written in [PREREGISTRATION.md](PREREGISTRATION.md) before measurement. Its session names and references to earlier result write-ups point into the original working tree and do not resolve here.

## Files

- `evaluate.py`, the Kaggle CPU run over the eight checkpoints and 66 starting boards
- `build_notebook.py`, packs the pinned sources into `life-fair.ipynb`
- `life-fair.ipynb`, the private Kaggle notebook that ran
- `life-fair-results.zip`, every predicted board, the starting boards and a provenance record with source hashes
- `audit.py`, rescores the predictions without PyTorch and writes `summary.json`
- `summary.json`, exact-board fractions, live-cell F1, pattern prefixes and paired intervals
- `render.py`, draws `life-fair.gif`, `random-boards.png` and `pattern-trajectories.png`

The recorded run also evaluated a gated looped arm. Its code and its entries in `summary.json` are removed here because the post does not report it. Its predictions remain in `life-fair-results.zip`, and `audit.py` skips them. Because of that removal, `evaluate.py` and `summary.json` differ from the copies in the archive and the notebook. The preregistration still describes three arms.

Not included: `kaggle-output.jpg`, a screenshot of the Kaggle output page.

## Run

```sh
python audit.py life-fair-results.zip summary.json --check
python render.py --archive life-fair-results.zip --summary summary.json --out .
```

`render.py` needs NumPy and Pillow. `audit.py` reads the checkpoint archive at `../life-loop/life-loop-results.zip`, which is [life/life-loop/life-loop-results.zip](../life-loop/life-loop-results.zip) in this repo. It also compares that archive and the source files with `git show` of the pinned commits under `experiments/loop-transformer/`, so it runs only inside a checkout of the original working tree. `build_notebook.py` reads the same Git objects and has the same limit.

To evaluate again, run `life-fair.ipynb` on Kaggle with Internet enabled and the life-loop Kaggle output attached as input. It runs `python evaluate.py --source-commit <commit>` and writes `/kaggle/working/life-fair-results.zip`.
