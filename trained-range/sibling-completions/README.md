# Sibling completions

The prompts, worker and scorer that [regular-layer-choice](../regular-layer-choice/) reuses for its `written` panel, from the earlier run they come from.

In that run Recurrent Llama 4 and its regular sibling wrote up to eight greedy tokens over the whole vocabulary at 1, 2, 8, 32 and 128 passes. [prepare.py](prepare.py) freezes the 88 prompts in [prompts.jsonl](prompts.jsonl): 80 digit questions from [trained-depth-sweep](../trained-depth-sweep/), 20 each of arithmetic, lookup, sorting and indexing, plus eight plain-language questions such as the capital of France. A completion counts as correct when its opening, after leading whitespace, is the expected answer.

Recurrent Llama 4 is pinned to `c466903f9ab35d827438d6a3fffcca95c47a5c1e` and the regular model to `004e96ace360c1a37c08f4555227136e845087b3`. The run used two Tesla T4 GPUs on Kaggle in FP16.

The design and predictions were written in [PREREGISTRATION.md](PREREGISTRATION.md) before measurement. Its session names and references to earlier result write-ups point into the original working tree and do not resolve here.

## Files

- `prepare.py`, picks the 80 digit questions from the depth sweep's corpus and adds the plain-language questions
- `prompts.jsonl`, the 88 frozen prompts
- `worker.py`, greedy generation for one checkpoint on one T4, with native-logit checks
- `launch.py`, runs both workers on two T4s and packs the rows, environment and source. `audit.py` compares it with the archived copy
- `audit.py`, the scorer, which also rescores the archive

## Run

```sh
python prepare.py                                   # rebuilds prompts.jsonl
python audit.py RESULTS.zip --out /tmp/summary.json   # scores the archive that launch.py writes on Kaggle
```

Not included: `sibling-completions-results.zip`, the run's archive. It holds the two checkpoints' Llama 3.2 tokenizer files, which Meta licenses separately. The post does not report this run, and `regular-layer-choice` builds its notebook from `prompts.jsonl` alone.
