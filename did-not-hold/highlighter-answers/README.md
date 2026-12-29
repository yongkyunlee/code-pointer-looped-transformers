# Highlighter answers

When a looped model settles early on a digit question, is its answer right, and was the earlier score reading the answer at all?

An earlier run scored only the first token after the prompt. Ouro-1.4B settled early on arithmetic and scored 14 of 48 at loop 4, and on 30 of 34 misses its first token was a space. This run lets each model generate up to six tokens at every exit and reads the first complete integer. On those 30 arithmetic questions, Ouro-1.4B again began with a space, and 7 of the spaces were followed by the correct digit, which raises its score to 21 of 48. `items.csv` keeps both scores for every row. The post uses the 21 of 48 in "Stopping before the trained depth". The loop where the first token settled did not clearly help predict correctness on held-out questions in any looped model. The loop where the full answer settled did help for Ouro-1.4B (Brier score reduction 0.041, 95% interval 0.008 to 0.064), but not clearly for the other models.

The 192 questions are 48 each of arithmetic, key lookup, color counting and digit ordering, with a one-digit answer. Arithmetic and lookup reuse the earlier corpus. The four checkpoints are pinned in `measure.py`: Ouro-1.4B at `574fa66c`, Ouro-2.6B at `1ed04250`, Recurrent Llama 4 at `c466903f` and the regular Llama at `004e96ac`. The regular Llama is read through its final head after layers 4, 8, 12, 14 and 16.

The design and predictions were written in [PREREGISTRATION.md](PREREGISTRATION.md) before measurement. Its session names and references to earlier result write-ups point into the original working tree and do not resolve here.

## Files

- `build_corpus.py`, rebuilds `corpus.jsonl` and solves every question independently
- `measure.py`, one Kaggle T4 worker that generates an answer at every exit of one model
- `build.py`, writes `highlighter-answers.ipynb`, the Kaggle notebook that runs the four workers
- `audit.py`, validates the archive and writes `items.csv` and `summary.json` with intervals and held-out scores
- `highlighter-answers-results.zip`, every generated continuation, gate result and receipt
- `reproduce.sh`, checks the corpus and runs the audit

## Run

```sh
python build.py                             # writes highlighter-answers.ipynb
python measure.py ouro corpus.jsonl out/    # on Kaggle, also ouro26, retro, dense
python audit.py highlighter-answers-results.zip
```

The audit needs only NumPy and loads no model. `reproduce.sh` first runs `build_corpus.py --check`, which reads the source corpus at `../highlighter-scale/corpus.jsonl`. That path resolves to [did-not-hold/highlighter-scale](../highlighter-scale/), which also holds the results archive that `audit.py` reads as `../highlighter-scale/highlighter-scale-results.zip`. `build.py` uses the shared notebook setup in [common/build_notebook.py](../../common/build_notebook.py).

Not included: `kaggle-version-1.jpg`, a Kaggle screenshot.
