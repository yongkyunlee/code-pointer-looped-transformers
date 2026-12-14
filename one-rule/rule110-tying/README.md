# Rule 110 tying

How close do a regular model's eight layer pairs need to be before it runs Rule 110 for 72 steps?

The model, data and training recipe are the Rule 110 arm of [dynamics-classes](../dynamics-classes/). The regular model trains with a penalty λ × Σᵢ ‖θᵢ − μ‖² that pulls each of its eight pairs toward their current average, at λ from 0 to 1 in eight steps. Seeds 17, 29, 43 and 71 cross those eight strengths with a fully looped model, 36 fits in all. Past step 8 each regular model is run two ways, repeating its last pair or a pair built from the average of its eight pairs. A ring's horizon is its first wrong cell, capped at 72.

This folder backs the post's tying paragraph. At λ = 0 the regular model kept 0 of 256 seed-ring forecasts exact through step 72. At λ = 0.1 it kept 255 of 256, like the looped model. The post has no figure from this folder. `horizons.png` shows the mean horizon at each strength.

The fits ran on the Mac CPU in FP32 with four threads. The dynamics-classes code is pinned at commit `cc827e85fcbe9cc53525af3c1d4af75a2205276a` of the original working tree.

The design and predictions were written in PREREGISTRATION.md before measurement. Its session names and references to earlier result write-ups point into the original working tree and do not resolve here. Its link to `../tying-dial/PREREGISTRATION.md`, the maze version of the same penalty, does not resolve here because the maze experiments are not included.

## Files

- `run.py`, the preflight check and all 36 fits
- `audit.py`, replays every checkpoint and writes `summary.json`, `per-seed.csv` and `per-ring.csv`
- `figures.py`, draws `horizons.png` from `per-seed.csv`
- `summary.json`, `per-seed.csv`, `per-ring.csv`, horizons, exact counts and pair distances
- `rule110-tying-results.zip`, the weights, predictions and training logs of all 36 fits, with a SHA-256 manifest

## Run

```sh
python run.py raw
python audit.py rule110-tying-results.zip --out .
python figures.py per-seed.csv horizons.png
```

`run.py` refuses to start if its sources have uncommitted changes. It imports `../dynamics-classes/dynamics.py` and reads `../dynamics-classes/dynamics-classes-results.zip`. `audit.py` reads the same archive. Both paths resolve to `one-rule/dynamics-classes/`, but that archive is not included there, so `run.py` and `audit.py` need it first. `figures.py` needs only `per-seed.csv`.
