# Highlighter answers

When a looped model settles early on a digit question, is its answer right, and was the earlier score reading the answer at all?

An earlier run scored only the first token after the prompt. Ouro-1.4B settled early on arithmetic and scored 14 of 48 at loop 4, and on 30 of 34 misses its first token was a space. This run lets each model generate up to six tokens at every exit and reads the first complete integer. On those 30 arithmetic questions, Ouro-1.4B again began with a space, and 7 of the spaces were followed by the correct digit, which raises its score to 21 of 48. `items.csv` keeps both scores for every row. This backs the second bullet of the post's "Results that did not hold up": early settling and the old first-token score did not track correctness. `settle-and-correctness.png` tests settle depth as a predictor of correctness on held-out seeds.

The 192 questions are 48 each of arithmetic, key lookup, color counting and digit ordering, with a one-digit answer. Arithmetic and lookup reuse the earlier corpus. The four checkpoints are pinned in `measure.py`: Ouro-1.4B at `574fa66c`, Ouro-2.6B at `1ed04250`, Recurrent Llama 4 at `c466903f` and the regular Llama at `004e96ac`. The regular Llama is read through its final head after layers 4, 8, 12, 14 and 16.

The design and predictions were written in [PREREGISTRATION.md](PREREGISTRATION.md) before measurement. Its session names and references to earlier result write-ups point into the original working tree and do not resolve here.

## Files

- `build_corpus.py`, rebuilds `corpus.jsonl` and solves every question independently
- `measure.py`, one Kaggle T4 worker that generates an answer at every exit of one model
- `build.py`, writes `highlighter-answers.ipynb`, the Kaggle notebook that runs the four workers
- `audit.py`, validates the archive and writes `items.csv` and `summary.json` with intervals and held-out scores
- `lookup_audit.py`, a later lookup rescoring that also accepts `name=digit`, written to `lookup-items.csv` and `lookup-sensitivity.json`
- `figures.py`, draws `answers-by-depth.png`, `accuracy-by-task.png`, `settle-and-correctness.png` and the `all-answers.html` atlas
- `lookup_figure.py`, draws `lookup-answer-formats.png`
- `highlighter-answers-results.zip`, every generated continuation, gate result and receipt
- `reproduce.sh`, runs the audit and figure steps in order

## Run

```sh
python measure.py ouro corpus.jsonl out/    # on Kaggle, also ouro26, retro, dense
python audit.py highlighter-answers-results.zip
python lookup_audit.py highlighter-answers-results.zip
python figures.py
python lookup_figure.py
```

The audit and figure steps need NumPy and Pillow and load no model. `reproduce.sh` first runs `build_corpus.py --check`, which reads the source corpus at `../highlighter-scale/corpus.jsonl`. That path resolves to [did-not-hold/highlighter-scale](../highlighter-scale/), which also holds the results archive that `audit.py` reads as `../highlighter-scale/highlighter-scale-results.zip`. `build.py` imports `build_notebook.py` from the parent folder, which is now at [common/build_notebook.py](../../common/build_notebook.py).

Not included: `kaggle-version-1.jpg`, a Kaggle screenshot.
