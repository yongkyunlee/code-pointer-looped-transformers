# Dynamics classes

Which one-dimensional systems can one shared layer pair keep simulating past the 8 steps it was trained on?

`dynamics.py` defines four systems on a 64-cell ring: Rule 110, diffusion, a one-cell shift and a coupled logistic map. For each system and seed (17, 29, 43, 71), a looped model runs one two-layer pair 8 times and a regular model runs 8 distinct pairs, with a target after every step. Both are then run for 72 steps on the same 64 held-out rings. Past step 8 the regular model repeats its last pair. A ring's horizon is the first step where any cell is off by more than 0.25, which for Rule 110 is one wrong bit.

This folder backs the post's Rule 110 paragraph. The looped model was exact on all 64 rings in all four seeds through step 72. The regular model's first error came at step 11.5 on average. Post figure `27_rule110.png` is drawn by [figures/post-figures/figures.py](../../figures/post-figures/figures.py) from this folder's `raw/` predictions, including the 51.9% wrong cells at step 72. `space-time.png` and `horizons.png` here show all four systems.

The models train from scratch on one Mac CPU process in FP32 with four threads. There are no external weights.

The design and predictions were written in PREREGISTRATION.md before measurement. Its session names and references to earlier result write-ups point into the original working tree and do not resolve here.

## Files

- `dynamics.py`, the four systems and the local ring Transformer
- `run.py`, the parity gate and all 32 fits, writing to `raw/`
- `audit.py`, rebuilds `summary.json` and `per-step.csv` from `raw/` or the results archive
- `figures.py`, draws `space-time.png` and `horizons.png`
- `bundle.py`, packs `raw/` and the sources into `dynamics-classes-results.zip`
- `summary.json`, horizons and paired differences per system and seed
- `per-step.csv`, error and survival at every step for every fit

## Run

```sh
python run.py gate
python run.py fit
python audit.py
python figures.py
python bundle.py
```

`run.py` refuses to start if `run.py`, `dynamics.py` or the preregistration has uncommitted changes, and records their last Git commit. `audit.py` and `figures.py` read `raw/` by default, or the archive with `--zip dynamics-classes-results.zip`. `raw/` is gitignored, so rerun the fits or obtain the archive first.

[rule110-tying](../rule110-tying/) imports `dynamics.py` and reads `dynamics-classes-results.zip` through `../dynamics-classes/`, which resolves here. The post-figure script looks for `dynamics-classes/raw/` beside its own folder, which here is `figures/dynamics-classes/raw/`. The data belongs in `one-rule/dynamics-classes/raw/`.

Not included: `dynamics-classes-results.zip` (39 MB, size).
