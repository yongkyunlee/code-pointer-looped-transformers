# Highlighter scale

Does a looped model settle on its prediction at an earlier loop for some kinds of text, and are its early predictions right?

[corpus.jsonl](corpus.jsonl) holds 240 passages: prose, C code, arithmetic and key lookup, with 12 test and 3 calibration passages per category for each of seeds 101, 202, 303 and 404. [CORPUS.md](CORPUS.md) gives the sources. [measure.py](measure.py) reads every token position of every passage on six pinned checkpoints: Ouro-1.4B, Ouro-2.6B, Recurrent Llama 4, the regular Llama, Huginn-0125 and Qwen2.5-1.5B. For each Ouro loop, a position counts as settled when its top token matches the loop-4 prediction, its distribution is within 0.15 total variation distance of the loop-4 distribution, and every later loop meets both conditions. Arithmetic and lookup passages end in a one-digit answer, so the run also scores the next token against it.

This folder backs the post's "Early settling means confidence" bullet. Ouro-1.4B settled at 2.35 loops on average on arithmetic, answered 14 of 48 arithmetic questions correctly at loop 4, and predicted a space on 30 of its 34 misses (`summary.json`: `models.ouro.category`, `models.ouro.answer` and the post hoc `models.ouro.posthoc_arithmetic_space`). [highlighter-answers](../highlighter-answers/) follows up on the space predictions.

The checkpoints are pinned by Hugging Face revision in `measure.py`. The run used two Tesla T4 GPUs on Kaggle.

The design and predictions were written in [PREREGISTRATION.md](PREREGISTRATION.md) before measurement. Its session names and references to earlier result write-ups point into the original working tree and do not resolve here.

## Files

- `build_corpus.py`, rebuilds `corpus.jsonl` from two checksum-verified public-domain archives
- `corpus.jsonl`, `CORPUS.md`, the frozen passages and their sources
- `measure.py`, measures one checkpoint on one T4, unpadded, with native-logit checks
- `build.py`, packs the sources into `highlighter-scale.ipynb`, which runs the six checkpoints across two T4s
- `audit.py`, recomputes the statistics from the results archive with NumPy only
- `figures.py`, draws `highlighter-scale.png` and, with `--budgets`, `llama-blocks-accuracy.png`
- `highlighter-scale-results.zip`, the raw token rows, logs and the source that ran
- `summary.json`, the audited settle loops, answer accuracy and bootstrap intervals

## Run

```sh
python build_corpus.py gutenberg.zip sqlite-amalgamation-3460100.zip --out corpus.jsonl
python audit.py highlighter-scale-results.zip --source-dir . --output summary.json
python figures.py highlighter-scale-results.zip summary.json highlighter-scale.png --budgets llama-blocks-accuracy.png
```

`build_corpus.py` needs NLTK's `gutenberg.zip` and the SQLite 3.46.1 amalgamation ZIP linked in CORPUS.md. To measure again, run `highlighter-scale.ipynb` on Kaggle with two T4 GPUs and Internet enabled. It writes `/kaggle/working/highlighter-scale-results.zip`. `build.py` imports `build_notebook.py` from the parent folder. That helper is now at [common/build_notebook.py](../../common/build_notebook.py).

Other folders read this one by its old relative path `../highlighter-scale/`. [loop-words](../loop-words/) and [highlighter-answers](../highlighter-answers/) read `corpus.jsonl` and, for highlighter-answers, the results archive. Both resolve here. [retrieval/short-answers](../../retrieval/short-answers/) keeps its own copies under `wave1/`.

Not included: `kaggle-version-1.jpg`, a Kaggle screenshot.
