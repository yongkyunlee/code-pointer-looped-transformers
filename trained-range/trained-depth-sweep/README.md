# Trained depth sweep

The 320 digit questions, Llama adapter and saved results of an earlier depth sweep that several experiments read.

[corpus.py](corpus.py) generates the questions, 80 for each prompt seed (101, 202, 303, 404), split evenly across arithmetic, lookup, sorting and indexing. [mcleish.py](mcleish.py) loads the pinned Recurrent Llama checkpoints and the regular sibling, and repeats the regular model's layers 7 to 12.

[regular-layer-choice](../regular-layer-choice/) and [sibling-completions](../sibling-completions/) take their digit questions from this run's corpus and reuse `mcleish.py`. [did-not-hold/exposure-ledger](../../did-not-hold/exposure-ledger/) reads the results archive.

The design and predictions were written in [PREREGISTRATION.md](PREREGISTRATION.md) before measurement. Its session names and references to earlier result write-ups point into the original working tree and do not resolve here.

## Files

- `corpus.py`, the 320 digit questions, with no model dependency
- `mcleish.py`, the pinned Recurrent Llama and regular-sibling loaders and the layer-repeat path
- `trained-depth-sweep-results.zip`, the raw logit rows, logs and the source that ran
