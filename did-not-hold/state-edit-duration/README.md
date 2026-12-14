# State-edit duration

If the subject's hidden state is replaced after loop 1, how many loops must the edit stay in place before the Recurrent Llama gives the donor's answer, and does the regular Llama behave differently?

A state edit replaces the hidden state of a prompt's subject tokens with a donor prompt's state at the same positions and depth. "The capital of France is" gets the subject state of "The capital of Japan is". `run.py` edits Recurrent Llama 4 after a single loop or after loops 1 to k, with and without its re-read input cut after the edit. It edits the regular Llama after a single layer or after layers 1 to k. On all 145 capital and continent facts, the Recurrent Llama kept its original answer after a loop-1 edit. It kept it on 106 even with the edit repeated after all 4 loops. Its regular sibling also mostly ignored the edit: edited after layer 10, the same depth, it gave the donor's answer on only 26. `explore.py` adds arms chosen after the sweep. Replacing the subject span of the prelude output, which the core re-reads on every loop, gave the donor's answer on 132 of 145. These numbers back the fourth bullet of the post's "Results that did not hold up". `france-logits.png` follows the France example loop by loop.

The checkpoints are pinned in `models.json`: Recurrent Llama 4 at `c466903f` and the regular Llama at `004e96ac`. Both run in FP32 on Apple MPS. The facts and donors are the frozen panels of [edit-thought-vs-memory](../edit-thought-vs-memory).

The design and predictions were written in [PREREGISTRATION.md](PREREGISTRATION.md) before measurement. Its session names and references to earlier result write-ups point into the original working tree and do not resolve here. The `explore.py` arms were not preregistered, and `summary.json` keeps them under `exploratory_not_preregistered`.

## Files

- `run.py`, the parity, no-op and eligibility gates and the preregistered sweep, one model per process
- `explore.py`, the later arms: late regular edits and the re-read input edit
- `adapter.py`, `prepare.py`, `attention.py`, `models.json`, copied from [question-swap](../../trained-range/question-swap), with the regular Llama loaded in FP32
- `analyze.py`, builds `summary.json` with fact-level bootstrap intervals
- `audit.py`, checks `raw.sha256` and rebuilds `summary.json`
- `figures.py`, draws `duration.png`, `outcomes.png`, `france-logits.png` and `social-card.png`/`.svg` from `summary.json`
- `raw/regular/`, `raw/llama4/`, `gate.json`, `measure.json` and `explore.json` for each model

## Run

```sh
python run.py gate regular
python run.py gate llama4
python run.py measure regular
python run.py measure llama4
python explore.py regular
python explore.py llama4
python analyze.py
python audit.py
python figures.py
```

`run.py` and `explore.py` expect an Apple Silicon Mac and the pinned checkpoints in the local Hugging Face cache. `run.py` reads the fact panels from `../edit-thought-vs-memory`, which is the sibling folder [did-not-hold/edit-thought-vs-memory](../edit-thought-vs-memory) in this repo too. `analyze.py`, `audit.py` and `figures.py` need only NumPy and Matplotlib.
