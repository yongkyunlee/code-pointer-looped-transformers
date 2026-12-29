# Stopping rule, scored after the space

**Status: not run.** This folder holds a prepared rerun of [stopping-rule](../stopping-rule/). The post does not report either one.

The first run scored the ten digits right after `Answer:`, where the models were about to write a space. This rerun adds one space to every prompt and changes nothing else, so the digits are scored where the models would write one. [PREREGISTRATION.md](PREREGISTRATION.md) gives the comparisons, the format check and the reason Huginn is left out. It was written before the rerun and after seeing the first results.

## Files

- `prepare.py`, writes `corpus.jsonl` from the first run's questions
- `build.py`, writes `stopping-rule-space.ipynb`, the Kaggle notebook. It embeds `worker.py` from [stopping-rule](../stopping-rule/) unchanged
- `audit.py`, checks the results archive and applies the first run's rules; writes `summary.json`

## Run

1. Upload `stopping-rule-space.ipynb` to Kaggle, select GPU T4 x2, turn Internet on and run all cells. The first run, with one more model, took about 8 minutes after setup.
2. Download `stopping-rule-space-results.zip` into this folder.
3. Score it.

```sh
python audit.py stopping-rule-space-results.zip
```

`audit.py` needs NumPy. It stops if the archive's sources differ from this folder, so do not edit the sources between the run and the audit.
