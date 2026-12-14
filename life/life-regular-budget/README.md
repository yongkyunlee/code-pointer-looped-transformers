# Life regular budget

With more training updates, does the regular Life model learn eight generations, and how many distinct boards do the regular and looped models then need?

An earlier run trained both arms for 1,024 updates, and the regular model solved 0 of 256 seed-board cases at generation 8 at every bank size. This run first trains nine regular fits on seed 17 with 16,384 boards, crossing 1,024, 4,096 and 16,384 updates with peak learning rates 0.001, 0.002 and 0.004. It also trains one dense untied baseline that plays no part in the choice. The preregistered rule picks the smallest update count, then the lowest rate, that reaches 61 of 64 at generation 8. Only 16,384 updates at 0.002 qualified (63 of 64). The matched sweep then trains both arms at that budget on banks of 64 to 16,384 boards for seeds 17, 29, 43 and 71, 72 fits in all. Each fit predicts the same 64 held-out boards at generations 8 and 32.

Both arms reached at least 244 of 256 at 64 boards, the smallest bank tested (`summary.json`, `primary`). The post cites no number from this folder directly. It set the training budget of [life-small-banks](../life-small-banks/), which keeps 16,384 updates at peak rate 0.002 and tests banks below 64. That folder's `build.py` takes its test boards, two reference checkpoints and its anchor counts from this run's results archive. [did-not-hold/reread-training](../../did-not-hold/reread-training/) imports `train.py` and `design.py` from here. `figures/post-figures/figures.py` draws `life-budget.png` from `summary.json`; the post does not show it.

The run used two Tesla T4 GPUs on Kaggle.

The design and predictions were written in [PREREGISTRATION.md](PREREGISTRATION.md) before measurement. Its session names and references to earlier result write-ups point into the original working tree and do not resolve here.

## Files

- `design.py`, the seeds, bank sizes, board banks, training schedules, pilot grid, selection rule and fit names
- `train.py`, the looped and regular Life models and the training loop
- `dense.py`, the dense untied baseline from an earlier Life run
- `worker.py`, the CPU replay gate and one GPU's half of the pilot or matched fits
- `launch.py`, runs the gate, the pilot, the selection and the matched sweep on two T4s, then packs the results archive and draws `life-regular-budget.png`
- `audit.py`, recomputes `summary.json` from the saved masks and checks it against the archived copy
- `build.py`, packs the frozen source and reference files into `life-regular-budget.ipynb`
- `life-regular-budget.ipynb`, `kernel-metadata.json`, the private Kaggle notebook that ran
- `life-regular-budget-results.zip`, the source that ran, gate records, and every fit's checkpoint, training log and predictions
- `life-regular-budget-preflight.zip`, the local gate run before the Kaggle run
- `summary.json`, `life-regular-budget.png`, the audited result and its plot

## Run

```sh
python audit.py life-regular-budget-results.zip --output summary.json
```

`audit.py` needs only NumPy. To train again, run `life-regular-budget.ipynb` on Kaggle with two T4 GPUs and Internet enabled. It unpacks the embedded source and runs `python launch.py`, which writes `/kaggle/working/life-regular-budget-results.zip`. `python launch.py --local-gate ZIP` runs only the CPU gate.

`worker.py` and `launch.py` expect a `reference/` folder beside them with the test boards, two earlier checkpoints and their checks. The notebook and both archives carry it under `source/reference/`. `build.py` creates it with `git show` from the results archive of an earlier run in the original working tree, which is not in this repo, so `build.py` does not run here.
