# Exposure ledger

Is a shared weight more fragile under noise because it is used on every loop, once the damage is counted per use?

`run.py` adds Gaussian noise to one matrix type at a time (q, k, v, o, up, gate, down), scaled to 0.1% to 30% of the matrix's Frobenius norm, with five noise directions. Four conditions apply it: the shared block on every visit, one regular layer, six regular layers, and the shared block on its first visit only. A separate arm rounds the same matrices to 4 bits. `audit.py` divides the damaged accuracy by the clean accuracy and tabulates it against exposure, the noise fraction times the number of uses. On the Llama digit panel, the shared curve sat above both regular curves at the three exposures the primary test covers (0.012, 0.04 and 0.12). Averaged over the seven matrix types, the shared core retained 0.29, 0.50 and 1.06 points more of its clean accuracy than the higher regular curve. The post reports the Llama result in "A small change to the state".

Recurrent Llama 4 at `c466903f` and the regular Llama at `004e96ac` answer 320 digit questions from an earlier depth sweep. `sham.py` checks that swapping a tensor for an identical copy changes no score.

The design and predictions were written in [PREREGISTRATION.md](PREREGISTRATION.md) before measurement. Its session names and references to earlier result write-ups point into the original working tree and do not resolve here.

## Files

- `setup_inputs.py`, verifies the source archives and copies the digit panel and model code into `raw/`
- `panels.py`, the digit panel
- `intervene.py`, the noise and 4-bit changes on one matrix slice, with a check of the executed use count
- `run.py`, the gate and the sweep, one fit at a time on Apple MPS
- `sham.py`, the identical-copy check
- `bundle.py`, packs `raw/` into the results archive
- `audit.py`, rebuilds `summary.json` and `curves.csv` from the archived predictions without loading weights
- `exposure-ledger-results.zip`, every prediction, gate record and the executed source. The run also covered small maze and Life models. The post does not report those panels, so `audit.py` and the other scripts here handle only the digits

## Run

```sh
python setup_inputs.py raw
python run.py gate raw | tee raw/gate.log
python run.py sweep raw | tee raw/sweep.log
python sham.py raw
python bundle.py raw exposure-ledger-results.zip
python audit.py exposure-ledger-results.zip --out summary.json --csv curves.csv
```

`audit.py` needs only NumPy. The measurement steps do not run from this repo as published. `setup_inputs.py` reads `../trained-depth-sweep/` as a sibling folder, which is now [trained-range/trained-depth-sweep](../../trained-range/trained-depth-sweep). It also takes `attention.py` and `sibling_adapter.py` with `git show` at a commit of the original working tree, and expects the `~/.venvs/loop-mac` environment. The results archive holds both files under `raw/source/`.
