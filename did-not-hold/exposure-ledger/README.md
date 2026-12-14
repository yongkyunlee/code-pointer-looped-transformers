# Exposure ledger

Is a shared weight more fragile under noise because it is used on every loop, once the damage is counted per use?

`run.py` adds Gaussian noise to one matrix type at a time (q, k, v, o, up, gate, down), scaled to 0.1% to 30% of the matrix's Frobenius norm, with five noise directions. Four conditions apply it: the shared block on every visit, one regular layer, six regular layers, and the shared block on its first visit only. A separate arm rounds the same matrices to 4 bits. `audit.py` divides the damaged accuracy by the clean accuracy and plots it against exposure, the noise fraction times the number of uses. On the Llama digit panel, the shared curve sat above the range of the two regular curves at every tested point. Counted per use, the shared core matrix kept 0.29 to 1.06 points more accuracy than the matching regular layers at equal exposure. On the small maze and Life models, the shared curve fell below the regular range at some points. The Llama result backs the fifth bullet of the post's "Results that did not hold up". The figures are `retention.png`, `exposure-band.png` and `four-bit.png`.

There are three panels. Recurrent Llama 4 at `c466903f` and the regular Llama at `004e96ac` answer 320 digit questions from an earlier depth sweep. The small looped and regular maze models from [repeat-control](../../one-rule/repeat-control) use 8 seed pairs on 128 boards, and the Life models from [life-loop](../../life/life-loop) use 4 seed pairs on 64 boards. `sham.py` checks that swapping a tensor for an identical copy changes no score.

The design and predictions were written in [PREREGISTRATION.md](PREREGISTRATION.md) before measurement. Its session names and references to earlier result write-ups point into the original working tree and do not resolve here.

## Files

- `setup_inputs.py`, verifies the source archives and copies the digit panel and model code into `raw/`
- `panels.py`, the digit panel and the maze and Life board panels
- `intervene.py`, the noise and 4-bit changes on one matrix slice, with a check of the executed use count
- `run.py`, the gate and the sweep, one fit at a time on Apple MPS
- `sham.py`, the identical-copy check
- `bundle.py`, packs `raw/` into the results archive
- `audit.py`, rebuilds `summary.json` and `curves.csv` from the archived predictions without loading weights
- `figures.py`, draws the three figures from `summary.json`
- `exposure-ledger-results.zip`, every prediction, gate record and the executed source

## Run

```sh
python setup_inputs.py raw
python run.py gate raw
python run.py sweep raw
python sham.py raw
python bundle.py raw exposure-ledger-results.zip
python audit.py exposure-ledger-results.zip --out summary.json --csv curves.csv
python figures.py summary.json --out .
```

`audit.py` and `figures.py` need only NumPy and Matplotlib. The measurement steps do not run from this repo as published. `setup_inputs.py` reads `../trained-depth-sweep/`, `../repeat-control/` and `../life-loop/`, each with its `*-results.zip`, as sibling folders. `trained-depth-sweep` is now [trained-range/trained-depth-sweep](../../trained-range/trained-depth-sweep), with its results archive. `repeat-control` is now [one-rule/repeat-control](../../one-rule/repeat-control), without its results archive because of its size. `life-loop` is now [life/life-loop](../../life/life-loop). `setup_inputs.py` also takes `attention.py` and `sibling_adapter.py` from [methods/mac-setup](../../methods/mac-setup) with `git show` at a commit of the original working tree, and expects the `~/.venvs/loop-mac` environment.
