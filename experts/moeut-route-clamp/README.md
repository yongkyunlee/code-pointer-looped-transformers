# MoEUT route clamp

Past its trained 9 passes, does MoEUT lose less when the extra passes reuse expert choices from the trained passes?

`cell.py` runs MoEUT 244M and 1.04B to pass 36 under five routing rules. Passes 1 to 9 run natively. From pass 10 on, each physical layer, router site and token takes its expert IDs from a source pass, and the gate weights are recomputed from the current scores. The rules are `free` (the native router), `hold9`, `cycle5-9`, `replay1-9` and `random` (one trained pass drawn per extra pass, seed 1729). For each of 128 C4 validation windows of 1,024 targets, it reads the native head after every pass and records summed NLL, nonfinite targets and top-1 hits. `e1-summary.json` holds the mean curves and the window-bootstrap differences from `free`. This backs the post's claim that replaying passes 1 to 9 lowered loss at pass 18 compared with free routing. `route-clamp-loss.png` is the post's figure `41_route_clamp.png`, byte for byte.

Checkpoints, training code, C4 shard and tokenizer use the same pins as [moeut-routes](../moeut-routes/spec.py). Before any rule runs, the gate checks that the pass-9 readout equals a native 9-pass forward byte for byte, and that the `free` NLL sums at passes 9 and 18 match the archived sums from [moeut-depth](../../trained-range/moeut-depth) to 1e-6 relative. Those archived values are written into `cell.py`.

The design and predictions were written in PREREGISTRATION.md before measurement. Its session names and references to earlier result write-ups point into the original working tree and do not resolve here. Its link to `../moeut-depth` now lives at `../../trained-range/moeut-depth`. The `k1-logit-hashes.json` it names is not in this folder; the gate in `cell.py` compares NLL sums instead.

## Files

- `cell.py`, the whole Kaggle notebook as one cell: environment setup, data preparation and one worker per checkpoint
- `e1-summary.json`, per-checkpoint gate results, loss and accuracy curves by rule, and differences from `free`
- `plot.py`, draws `route-clamp-loss.png` from `e1-summary.json`
- `route-clamp-loss.png`, loss and top-1 accuracy by pass, one panel per checkpoint

## Run

Paste `cell.py` into a Kaggle notebook with GPU T4 ×2 and Internet on, and run it. It installs PyTorch 2.3.1 and Triton 2.3.1 in a separate environment, downloads the pinned release, and writes `e1-summary.json`, `e1-244M.json` and `e1-1040M.json` to `/kaggle/working`. Then draw the figure locally:

```sh
python plot.py
```

`plot.py` needs only NumPy and Matplotlib and reads `e1-summary.json` beside it. The per-window files `e1-244M.json` and `e1-1040M.json` are not included. The code reads no other folder.
