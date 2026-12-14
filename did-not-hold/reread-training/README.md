# Re-read training

Does adding the input before every loop, with nothing else changed, make a small looped model stable?

`run.py` trains pairs of small looped Transformers from scratch that differ in one line. The carry-only arm computes B(h) on every loop after the first. The re-read arm computes B(h + E), adding the same input embedding E before every loop. Each pair shares its initial weights, training data, optimizer and number of updates. There are three tasks, Rule 110, Game of Life and mazes, and four training seeds, 17, 29, 43 and 71, for 24 fits. Rule 110 and Life train for 1,000 updates and mazes for 1,200. After training, `run.py` measures how a 0.1% change to the state grows, whether the answer comes back after the state is swapped with another item's, and how far each model extrapolates past its training depth. Neither arm recovered from a full state swap. Exact recovery was 0 on Rule 110 and mazes and 0.4% in both arms on Life. The extrapolation differences changed sign across seeds. This backs the last bullet of the post's "Results that did not hold up". The figures are `horizons.png` and `growth.png`.

The test panels are 64 Rule 110 rings scored to step 72, 64 Life boards scored at generation 32 and 128 mazes scored at 16 loops. Training runs on a Mac CPU in FP32.

The design and predictions were written in [PREREGISTRATION.md](PREREGISTRATION.md) before measurement. Its session names and references to earlier result write-ups point into the original working tree and do not resolve here.

## Files

- `study.py`, the task definitions, the two arms and the test panels, built on earlier folders' code
- `run.py`, trains one task, seed and arm and records the clean, changed and swapped trajectories in `raw/`
- `audit.py`, packs `raw/` into the results archive, checks the seed pairing and writes `summary.json`
- `figures.py`, draws `horizons.png` and `growth.png` from `summary.json`
- `summary.json`, per-fit records and paired differences with Student t intervals over the four seeds
- `reread-training-results.zip`, every checkpoint, trajectory and the executed source

## Run

```sh
python run.py rule110          # also life, maze; --seed and --arm select one fit
python audit.py --pack         # packs raw/ first, then audits
python audit.py --replay       # also re-evaluates every archived checkpoint
python figures.py
```

`study.py` imports code from sibling folders by their old relative paths. The maze arm's code in `../maze/` is not included in this repository, so `study.py` runs only the Rule 110 and Life arms after its imports are repointed. `../dynamics-classes/` is [one-rule/dynamics-classes](../../one-rule/dynamics-classes), `../life-loop/` is [life/life-loop](../../life/life-loop) and `../growth-and-break/` is [trained-range/growth-and-break](../../trained-range/growth-and-break). `../life-regular-budget/`, which supplies the Life model and rule, is now [life/life-regular-budget](../../life/life-regular-budget). Until these paths are pointed at the new folders, `run.py` and `audit.py` do not import as published. `figures.py` reads only `summary.json` and needs Matplotlib and NumPy. `run.py` also refuses to start unless `study.py`, `run.py` and `PREREGISTRATION.md` are committed in Git. `audit.py` checks the sibling sources against commit `cc74dca7` of the original working tree.
