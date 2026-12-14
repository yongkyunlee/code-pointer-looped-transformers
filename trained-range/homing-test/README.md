# Homing test

After a looped model's whole hidden state is replaced by another question's state, does it return to its own answer?

At loop 8, [homing.py](homing.py) replaces the state at every position with a mix of the model's own state and a donor question's state, `(1 − t)·own + t·donor`, for t of 0, 0.25, 0.5, 0.75 and 1. The run then continues to loop 64 on the recipient's own input. At every loop it records the top token and the full-vocabulary probability of both the recipient's answer and the donor's answer. Each model gets 300 recipients from [prompts.jsonl](prompts.jsonl). Each recipient is paired with a donor of the same family and token length that the model answers correctly and whose answer differs. The models are Recurrent Llama 4 and 32, Huginn-0125, Ouro-1.4B, and the regular Llama sibling as a reference without a loop.

The post's figure `21_path_independence.png` is drawn by `figures.py`, which writes it straight into the post's image folder of the original working tree. It counts, for each model, how many of the 300 questions give their own answer, the swapped-in answer or neither from loop 4 to 64. [homing.gif](homing.gif) animates the same full swap at t = 1. The post's counts of questions back at their own answer after the swap, for example 300 of 300 for both Recurrent Llamas, 297 for Huginn and 3 for Ouro at loop 24, come from [summary.json](summary.json).

Checkpoints are pinned by commit in [models.json](models.json). The run used a Mac mini (Apple M6, 32 GiB) on MPS, in FP32 for the two Recurrent Llamas and FP16 for the other models. `adapter.py`, `prepare.py`, `attention.py`, `gates.py`, `models.json`, `prompts.jsonl` and `pairs.jsonl` are byte-identical to the copies in [../question-swap/](../question-swap/).

The design and predictions were written in [PREREGISTRATION.md](PREREGISTRATION.md) before measurement. Its session names and references to earlier result write-ups point into the original working tree and do not resolve here.

## Files

- `homing.py`, the gate (native parity, controls, exact replay at t = 0) and the measurement, one model per process
- `adapter.py`, `attention.py`, one loop of each model with its state exposed, and FP32 attention for MPS
- `prepare.py`, `gates.py`, the tokenizer-only panel and the parity checks
- `swapframe.py`, a readout of the mixed state at loop 8 for the animation, added after the main run
- `run_all.sh`, the order the gates and measurements ran in
- `analyze.py`, builds `summary.json` with bootstrap intervals from `raw/`
- `audit.py`, checks `raw/` against `raw.sha256` and that `summary.json` rebuilds exactly
- `figures.py`, draws the post's `21_path_independence.png`, `homing.gif`, `homing-strip.png`, `shares.png`, `dose.png` and `social-card.png` and `.svg`
- `raw/MODEL/`, per-model gate and measurement receipts, `panel.json`, `swapframe.json`, and one `shard-*.json` per batch of recipients of one token length

## Run

```sh
python homing.py gate llama4
python homing.py measure llama4          # run_all.sh runs both stages for every model
python swapframe.py llama4
python analyze.py                        # writes summary.json
python audit.py                          # add --write-hashes to rewrite raw.sha256
python figures.py                        # writes the figures here, or to a folder given as an argument
```

`homing.py` and `swapframe.py` expect an Apple Silicon Mac and the pinned checkpoints in the local Hugging Face cache. `run_all.sh` calls a virtual environment path from the original machine. `analyze.py`, `audit.py` and `figures.py` need only NumPy and Matplotlib and read the saved `raw/` files.
