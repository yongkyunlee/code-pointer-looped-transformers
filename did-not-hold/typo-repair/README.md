# Typo repair

Do Ouro's later loops move a misspelled word's state toward the correctly spelled word's state?

`run.py` reads the hidden state of the last token of a target word after every block, in a clean sentence and in the same sentence with a typo. `audit.py` measures the cosine between the two states after subtracting the mean clean state at that pass. A typo counts as repaired at the first pass where the cosine reaches a cutoff set on 80 pairs of clean paraphrases. The matched control compares the typo with a different real word, the clean target from the other half of the same block. The typo's state moved by the same amount toward that word, so the movement was not repair. This backs the third bullet of the post's "Results that did not hold up".

`prompts.json` holds 400 clean and typo pairs with one to three edits, built by `stimuli.py` from seed 418603. Each item also asks a yes-or-no question, scored at every loop. Ouro-1.4B at `574fa66c` runs its 4 native loops and continues to loop 8. Qwen2.5-1.5B at `8faed761` is the regular reference. Both run in FP16 on Apple MPS.

The design and predictions were written in [PREREGISTRATION.md](PREREGISTRATION.md) before measurement. Its session names and references to earlier result write-ups point into the original working tree and do not resolve here.

## Files

- `stimuli.py`, generates `prompts.json` from `/usr/share/dict/words`
- `run.py`, the gate, calibration and test runs for one model per process
- `audit.py`, recomputes `summary.json` and `items.csv` from `raw/` or the results archive
- `figures.py`, draws `similarity-depth.png` and `repair-sentence.png` from `summary.json`
- `summary.json`, cutoffs, first repairs, control crossings and yes-or-no accuracy by loop
- `items.csv`, the first crossing and every forced-choice answer per item
- `typo-repair-results.zip`, raw states, receipts and the executed source, with its SHA-256 in `typo-repair-results.zip.sha256`

## Run

```sh
python run.py ouro gate
python run.py ouro calibration
python run.py ouro test       # also qwen
python audit.py typo-repair-results.zip --out summary.json --items items.csv
python figures.py summary.json --out .
```

`run.py` expects an Apple Silicon Mac and the pinned checkpoints in the local Hugging Face cache, and writes to `raw/`. Every phase first checks with `git show` that `PREREGISTRATION.md` matches its committed copy at `experiments/loop-transformer/typo-repair/`, a path in the original working tree, so `run.py` fails here as written. Calibration and test also need a passed gate for both models. `audit.py` and `figures.py` need only NumPy and Matplotlib.
