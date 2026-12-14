# Loop words

With the same kind of trained reader at every depth, is a looped model's intermediate state closer to its final answer than a regular model's?

The first-pass contrast in [contrast-figures](../contrast-figures) read the regular models' middle layers with a head built for their last layer. Here every model gets the same reader at every depth. For each site and held-out seed, `readers.py` fits a ridge map from the state to the input of the model's own final vocabulary head, trained on 180 passages and scored on the 60 withheld ones. At three-quarters depth the reader recovered the final top token 60.0% of the time from Recurrent Llama (loop 3) and 61.3% from its regular sibling (layer 12). The paired difference was −1.4 points (95% interval −2.6 to −0.2), so the registered 10-point advantage failed. Ouro-1.4B scored 80.7% and Qwen2.5-1.5B 61.2%. The post reports the Llama pair in the first bullet of "Results that did not hold up".

The 240 passages are the Wave 1 highlighter corpus, seeds 101, 202, 303 and 404. The four checkpoints are pinned in `models.py`: Recurrent Llama 4 at `c466903f`, the regular Llama at `004e96ac`, Ouro-1.4B at `574fa66c` and Qwen2.5-1.5B at `8faed761`. The run also measures an unfitted output-head control, a vocabulary-space alignment and a donor-passage control.

The design and predictions were written in [PREREGISTRATION.md](PREREGISTRATION.md) before measurement. Its session names and references to earlier result write-ups point into the original working tree and do not resolve here.

## Files

- `models.py`, pinned loading and the four read sites per model
- `readers.py`, the fitted reader, the output-head control and the vocabulary alignment
- `worker.py`, captures states for one model on one Kaggle T4, fits the readers and scores held-out passages
- `build.py`, writes `loop-words.ipynb`, the Kaggle notebook that runs all four workers on two T4s
- `audit.py`, rebuilds `summary.json` from the raw token rows, with paired bootstrap intervals
- `figure.py`, draws `word-grid.png`, `agreement.png` and `drift.png` from `summary.json`
- `summary.json`, per-site agreement, contrasts, intervals and the decision for each registered rule
- `loop-words-results.zip`, token-level records, receipts, the corpus and the executed source

## Run

```sh
python worker.py retro corpus.jsonl out/    # on Kaggle, also dense, ouro, qwen
python audit.py loop-words-results.zip summary.json
python figure.py summary.json .
```

`audit.py` and `figure.py` need only NumPy and Pillow. `audit.py --wave1-root DIR` adds optional context from the `maze-film` and `ouro-depth-sweep` archives, looked up as sibling folders of this one. The `maze-film` experiment is not included in this repository, and the `ouro-depth-sweep` archive is left out of [trained-range/ouro-depth-sweep](../../trained-range/ouro-depth-sweep) because of its size. The audit runs without them.

`build.py` reads the corpus from `../highlighter-scale/corpus.jsonl`, which resolves to [did-not-hold/highlighter-scale](../highlighter-scale/), and imports `build_notebook.py` from the parent folder. That helper is now at [common/build_notebook.py](../../common/build_notebook.py). The corpus is also inside `loop-words-results.zip`. Not included: `kaggle-version-1.jpg`, a Kaggle screenshot.
