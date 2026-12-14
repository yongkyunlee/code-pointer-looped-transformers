# Tying dial

If an eight-block regular stack is trained with a penalty that pulls its blocks toward a shared pair, does it keep more of its score when it runs past its trained depth?

Every model trains at exactly eight block calls on 9×9 mazes or eight-bit binary sums, with loss only after the last call, for seeds 1729 to 1736. The regular stack starts as four copies of one pair. During training, a penalty with strength λ pulls each odd block toward the mean of the odd blocks and each even block toward the mean of the even blocks. The λ grid is 0 and seven values from 0.000001 to 1. The ninth condition is the looped model: one real pair called four times. At test time every checkpoint runs its eight blocks, then repeats blocks 7 and 8 twelve more times to reach 32 calls. The score is path F1 on 128 held-out 17×17 mazes, or exact sums on 24-bit additions.

The post's maze paragraph gives the retention numbers measured here. From 8 to 32 calls, the regular stack at λ = 0 kept 82.8% of its maze path F1 and the looped model kept 76.2% (`summary.json`, `per_task.maze.arms`, `retention`). [repeat-control](../repeat-control/) reuses these checkpoints to add the middle-pair rule behind the post's 17.2%. The post has no figure from this folder.

`w1-repeat.json` is a post hoc check against [recipe-robustness](../recipe-robustness/), whose λ = 0 regular models have the same inputs and weights. On 24-bit sums these checkpoints scored 91.6% at 8 calls. At 32 calls they scored 4.2% when block 5 was repeated, as in recipe-robustness, and 80.6% when the last pair was repeated. One maze checkpoint (seed 1733, λ = 0.0001) failed a registered FP16 precision check at 32 calls. `precision_diagnostic.py` reran it in FP32, with the result in `precision-summary.json`.

The run used two Tesla T4 GPUs on Kaggle. The full results archive is checked by `tying-dial-results.zip.sha256`.

The design and predictions were written in [PREREGISTRATION.md](PREREGISTRATION.md) before measurement. Its session names and references to earlier result write-ups point into the original working tree and do not resolve here.

## Files

- `worker.py`, trains and scores one task, condition and seed
- `run.py`, runs all fits on two T4s and packs the results archive
- `build_notebook.py`, `tying-dial.ipynb`, the Kaggle notebook and its builder
- `audit.py`, rebuilds `summary.json` and `per-seed.csv` from the results archive without running a model
- `figures.py`, draws `tying-dial.png`, `scores-by-depth.png`, `block-distance.png` and `repetition-rule.png`
- `w1_repeat.py`, `w1-repeat.json`, the post hoc comparison of the two repeat rules
- `precision_diagnostic.py`, `tying-dial-precision.zip`, `precision-summary.json`, the FP32 rerun of the failed checkpoint
- `summary.json`, `per-seed.csv`, the audited scores, retention and bootstrap intervals

## Run

```sh
python audit.py tying-dial-results.zip --out summary.json
python w1_repeat.py --archive tying-dial-results.zip --out w1-repeat.json
python precision_diagnostic.py audit tying-dial-precision.zip tying-dial-results.zip --out precision-summary.json
python figures.py summary.json --out . --w1-repeat w1-repeat.json
```

Only `figures.py` runs in this repository as is; it needs Pillow. The other three need the results archive, which is not included. `audit.py`, `w1_repeat.py` and `build_notebook.py` also read sources and the recipe-robustness archive with `git show` at `experiments/loop-transformer/...` paths of the original working tree, set by `--repo`. Those paths correspond to [one-rule/recipe-robustness](../recipe-robustness/), [one-rule/maze](../maze/) and [one-rule/maze-recipes](../maze-recipes/) here. `worker.py` and `run.py` import `w1_worker.py`, `w1_run.py` and `fit_recipe.py`, which the notebook unpacks from those folders.

Not included: `tying-dial-results.zip` (90 MB, size) and the Kaggle version screenshot `kaggle-version-4.jpg`.
