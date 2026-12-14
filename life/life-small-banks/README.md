# Life small banks

How many distinct training boards does each model need to learn eight generations of Life?

The sweep trains 40 fresh Life models on Kaggle: the looped and regular arms with a target at every step, at banks of 4, 8, 16, 32 and 64 distinct boards, for seeds 17, 29, 43 and 71. Every fit takes 16,384 AdamW updates in batches of 16, so a smaller bank shows each board more often. The model and loss come from [life-loop/train.py](../life-loop/train.py) at `24a3843f379f525211beb8c75cfe9a063277cae2`, adapted in [train.py](train.py). Each fit then predicts the same 64 held-out boards at generations 8 and 32. The primary endpoint is the smallest bank at which an arm gets at least 244 of 256 seed-board cases exactly right at generation 8.

This backs the post's claim that the looped model learned 8 generations of Life from 8 training boards and the regular model needed 64 (`30_life_small_banks.png`, redrawn from `summary.json` by [figures/post-figures/primer_figures.py](../../figures/post-figures/primer_figures.py)). The checkpoints are also the input to [life-layer-rules](../life-layer-rules/).

The design and predictions were written in [PREREGISTRATION.md](PREREGISTRATION.md) before measurement. Its session names and references to earlier result write-ups point into the original working tree and do not resolve here.

## Files

- `design.py`, the board banks, training schedules, seeds, bank sizes and fit names
- `train.py`, the Life model and the training loop
- `worker.py`, the CPU replay gate and one GPU's half of the 40 fits
- `launch.py`, runs the gate, then two workers on two T4s, and packs the results archive
- `audit.py`, recomputes `summary.json` from the saved masks in the archive and checks it against the archived copy
- `figure.py`, the plotting function `launch.py` uses for `life-small-banks.png`
- `build.py`, packs the frozen source and reference files into `life-small-banks.ipynb`
- `life-small-banks.ipynb`, `kernel-metadata.json`, the private Kaggle notebook that ran
- `life-small-banks-results.zip`, the source that ran, gate records, and every fit's checkpoint, training log and predictions
- `life-small-banks-preflight.zip`, the local gate run before the Kaggle run
- `kaggle-run.json`, `kaggle-v1-log.txt`, `kaggle-v2-log.txt`, the two Kaggle versions; version 1 found no GPU and stopped before training
- `summary.json`, `life-small-banks.png`, the audited result and its plot

## Run

```sh
python audit.py life-small-banks-results.zip --output summary.json
```

`audit.py` needs only NumPy. To train again, run `life-small-banks.ipynb` on Kaggle with two T4 GPUs and Internet enabled. It unpacks the embedded source and runs `python launch.py`, which writes `/kaggle/working/life-small-banks-results.zip`. `python launch.py --local-gate ZIP` runs only the CPU gate.

`worker.py` and `launch.py` expect a `reference/` folder beside them with the test boards, two earlier checkpoints and their schedule checks. The notebook and both archives carry it under `source/reference/`. `build.py` creates it with `git show` from the original working tree, including the results archive of the earlier [life-regular-budget](../life-regular-budget/) run. That archive is in this repo, but `build.py` reads it from Git history, so `build.py` does not run here.
