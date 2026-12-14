# Stopping rule

Can a rule that sees only the loops run so far pick an exit that beats the best fixed depth?

`worker.py` runs each model to every listed exit on two-digit addition and five-pair key lookup questions, and saves the logits of the ten digits after `Answer:`. `audit.py` then replays the stopping rules offline. Each rule stops at the first exit where the top digit's probability passes a threshold, where two consecutive exits pick the same digit, or where the state stops changing. Thresholds are tuned on 80 calibration questions and scored on 240 test questions. For Recurrent Llama 4, "stop when two loops agree" got 31 of 240 right at 26.6 layer passes on average. Stopping after one loop got 41, and an oracle that picks the earliest correct exit got 45. These are the numbers in the sixth bullet of the post's "Results that did not hold up". The figures are `stopping-rule.png`, `family-stopping-rules.png` and `fixed-depth-accuracy.png`.

The checkpoints are pinned in `worker.py`: Ouro-1.4B at `574fa66c`, Huginn-0125 at `bb6621b6`, Recurrent Llama 4 at `c466903f`, Recurrent Llama 8 at `45f95e3b` and the regular Llama at `004e96ac`. The regular Llama's early exits apply its final head to a middle layer. The corpus uses seeds 113, 227, 349 and 461, with the ten answer digits balanced in every panel.

The design and predictions were written in [PREREGISTRATION.md](PREREGISTRATION.md) before measurement. Its session names and references to earlier result write-ups point into the original working tree and do not resolve here.

## Files

- `build_corpus.py`, writes `corpus.jsonl`, the 320 answer-balanced questions
- `worker.py`, collects the digit readouts of one model on one Kaggle T4
- `build.py`, writes `stopping-rule.ipynb`, the Kaggle notebook that runs all five workers
- `audit.py`, replays the rules from the raw traces and writes `summary.json` and `per-seed.csv`
- `figure.py`, draws the three figures from `summary.json`
- `stopping-rule-results.zip`, the raw readouts, gate checks and receipts

## Run

```sh
python build_corpus.py
python worker.py retro4 corpus.jsonl out/    # on Kaggle, also ouro, huginn, retro8, dense
python audit.py stopping-rule-results.zip summary.json --per-seed per-seed.csv
python figure.py summary.json .
```

`audit.py` needs NumPy and `figure.py` needs Pillow. `audit.py --example PROMPT_ID` prints every digit prediction for one question. `build.py` imports `build_notebook.py` from the parent folder, which is now at [common/build_notebook.py](../../common/build_notebook.py).

Not included: `kaggle-version-1.jpg`, a Kaggle screenshot.
