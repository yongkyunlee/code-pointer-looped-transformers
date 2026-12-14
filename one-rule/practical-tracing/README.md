# Practical tracing

Does a one-layer loop learn to follow variable assignments through a program with fewer training programs than an eight-layer regular model?

`tracing.py` builds programs of four chains of assignment lines (`x_h = x_{h-1}`, ..., `x_1 = digit`) over 64 variable names. The question names the start of one chain, and the answer is the digit at its end. The looped model runs one shared layer (67,978 weights) for 8 steps. The regular model runs eight distinct layers (418,762 weights). Both get a target after every hop. Seeds 17, 29, 43 and 71 cross six training banks from 8,192 to 262,144 programs, 48 fits. The test uses 256 fresh programs per hop count from 1 to 16. Hops 9 to 16 are read after 16 steps, with the regular model repeating its last layer.

This folder backs the post's program-tracing paragraph. At hop 8 the loop reached 997 of 1,024 exact answers with 16,384 training programs. The regular model stayed near chance, 260 of 1,024, even with 262,144. On 16-hop chains both fell to 9% to 15%. Chance is about 1 in 4. The run ran on Kaggle with two T4 GPUs.

The design and predictions were written in PREREGISTRATION.md before measurement. Its session names and references to earlier result write-ups point into the original working tree and do not resolve here.

## Files

- `tracing.py`, the programs, both models, training and scoring
- `worker.py`, runs one slice of the fits on one device, one JSON per fit
- `launch.py`, starts four workers, writes the summary and packs `practical-tracing-results.zip`
- `build_cell.py`, writes `cell.py`, a self-contained Kaggle cell with the sources embedded
- `cell.py`, the cell that ran

## Run

```sh
python build_cell.py .
python launch.py
```

Paste `cell.py` into a Kaggle notebook with GPU T4 ×2 and run it. `launch.py` writes to `/kaggle/working/` on Kaggle and to `local-out/` elsewhere, and falls back to the CPU without a GPU.

The Kaggle run's results archive and summary are not in this folder. The run kept scores but no weights. [tracing-inside](../tracing-inside/) refits eight of these models on the CPU and imports `tracing.py` through `../practical-tracing/`, which resolves here.
