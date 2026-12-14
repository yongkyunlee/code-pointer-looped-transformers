# Question swap

How long does an old question keep its hold on a looped model after the input changes, and does the model recover its answer after its carried state is replaced?

The run has two parts on six checkpoints: Huginn-0125, Recurrent Llama 4 and 32, Parcae 1.3B, Ouro-1.4B and the regular Llama sibling. P1 applies to the re-reading models. It loops on one prompt for r loops, then switches the re-read input to a paired prompt that differs by one token, such as France and Japan, and records how many loops pass before the top token becomes the new answer. P2 replaces the carried state at loop 8 for 300 correctly answered prompts per model and continues on the prompt's own input. The state is replaced at every position or only the last, with a donor prompt's state, the model's own starting state, or norm-matched noise. The model then runs 24 more loops, or the regular model's last eight layers.

The bottom panel of the post's figure `20_state_anchor.png` is drawn by `figures/post-figures/figures.py` from the P2 donor and starting-state curves in [summary.json](summary.json). The post's statement that re-reading models return to 296 to 300 of 300 correct answers after the swap while Ouro stays at 0 comes from the same file. [homing-test](../homing-test/) repeats the full swap with partial mixes and both answers' probabilities.

Checkpoints are pinned by commit in [models.json](models.json). The run used a Mac mini (Apple M6, 32 GiB) on MPS, one checkpoint per process and offline. [MODEL_PATHS.md](MODEL_PATHS.md) traces each model's input path and carried state in the pinned source. [DISPLAY.md](DISPLAY.md) records an extension of the Paris and Tokyo display made before the interventions ran.

The design and predictions were written in [PREREGISTRATION.md](PREREGISTRATION.md) before measurement. Its session names and references to earlier result write-ups point into the original working tree and do not resolve here.

## Files

- `prepare.py`, `pairs.jsonl`, `prompts.jsonl`, the tokenizer-only builder and its 200 pairs and 2,057 prompts
- `adapter.py`, `attention.py`, one loop of each model with its state exposed, and FP32 attention for MPS
- `gates.py`, the native parity checks, the no-op controls and the P2 eligibility screen
- `measure.py`, the P1 switches and P2 wipes
- `run.py`, the `gate`, `measure` and `parcae-p2` stages, one model per process with receipts
- `diagnose.py`, the Parcae gate diagnosis; `parcae_p2.py`, Parcae's P2 run
- `tokens.py`, writes the token record of every prompt
- `audit.py`, checks the archive and recomputes every count and paired bootstrap into `summary.json`
- `figures.py`, draws `paris-tokyo.png`, `latency.png` and `recovery.png`
- `pack.py`, writes `question-swap-results.zip`
- `question-swap-results.zip`, the raw rows, receipts, logs and sources of the run, with `.sha256` beside it
- `summary.json`, per-model P1 latencies, P2 recovery curves by wipe and parity checks

## Run

From the saved archive, without a GPU:

```sh
shasum -a 256 -c question-swap-results.zip.sha256
python audit.py question-swap-results.zip --out /tmp/summary.json
cmp summary.json /tmp/summary.json
python figures.py /tmp/summary.json --out /tmp
```

The full run, on an Apple Silicon Mac with the pinned checkpoints in the local Hugging Face cache:

```sh
python prepare.py
python run.py gate llama4 --batch 24          # each of huginn llama4 llama32 parcae ouro regular
python diagnose.py
python run.py measure llama4 --batch 24       # each of regular llama4 llama32 ouro huginn
python run.py parcae-p2 parcae --batch 24
python tokens.py
python audit.py . --out summary.json
python figures.py summary.json
python pack.py
```

The run writes `raw/`, which is ignored by Git here and packed into the archive. `pack.py` also reads the first runner with `git show 21e1e25:experiments/loop-transformer/question-swap/...`, a commit and path in the original working tree, so it does not run here. The archive already holds that copy under `first-run-source/`.
