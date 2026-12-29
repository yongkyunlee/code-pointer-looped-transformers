# Loops vs written steps

Do more loops let a model skip writing its steps, make written steps matter less, or hide the steps it does not write?

The task is a chain of single-digit variables, `a=4, b=a+3, c=b-2, ...`, built by [tasks.py](tasks.py), and the question asks for the last value. [run.py](run.py) runs three tests on Ouro-1.4B, Recurrent Llama 4 and the regular Llama sibling. The first compares direct answers at several loop counts with answers after written steps. The second writes the steps with one wrong value and checks whether the answer follows the writing or the problem. The third records the last prompt token's hidden state after every loop or layer and fits linear probes for values the model never wrote.

This backs the post's section on loops and written reasoning, and its figures `30_written_steps_setup.png`, `31_loops_vs_written.png` and `32_corrupted_steps.png`, all drawn by `figures.py`. The script also draws `33_hidden_step_probes.png`, which the post no longer uses because of the limits below. The PNGs in this folder show every loop count that ran, and the post's versions stop at 8 loops. The prompt-only probe accuracy in the post comes from [prompt_baseline.py](prompt_baseline.py), which was added after the run.

The checkpoints are pinned by revision in [models.json](models.json). Only `ouro`, `llama4` and `regular` are used. The loop counts and item counts for each test are in [config.json](config.json).

The design and predictions were written in [PREREGISTRATION.md](PREREGISTRATION.md) before measurement. Its session names and references to earlier result write-ups point into the original working tree and do not resolve here. `PREREGISTRATION.sha256` holds the SHA-256 of `PREREGISTRATION.md`, `config.json`, `tasks.py` and `run.py`, recorded before any scored run.

## Files

- `tasks.py`, the chain generator and the direct, written and corrupted prompt formats
- `run.py`, the gate, pilot and three tests, one model and stage per process
- `run_all.sh`, the order used for the scored run
- `analyze.py`, the preregistered predictions and probes; writes `summary.json`
- `posthoc.py`, the prompt-only probe baseline and probe accuracy by chain length; writes `surface_baseline.json` and `probe_by_k.json`
- `prompt_baseline.py`, a stronger prompt-only baseline, with its settings chosen by cross-validation; reads only `raw/ouro/t3.json` and writes `prompt_baseline.json`
- `figures.py`, draws the three PNGs and the four post figures from `summary.json` and `surface_baseline.json`
- `adapter.py`, `prepare.py`, `attention.py`, `models.json`, copied unchanged from [homing-test](../../trained-range/homing-test/)
- `raw/MODEL/`, the `gate`, `pilot`, `side`, `t2` and `t3` records for each model

Not included: `raw/MODEL/t3_states.pt`, the FP16 hidden states for the probes (39 to 79 MB each), left out for size. `run.py MODEL t3` writes them again.

## Run

```sh
./run_all.sh
python analyze.py
python posthoc.py
python figures.py
```

`run.py` takes a model (`ouro`, `llama4`, `regular`) and a stage (`gate`, `pilot`, `side`, `t2`, `t3`). `run_all.sh` runs `side`, `t2` and `t3` for all three models with `~/.venvs/loop-mac/bin/python`. It expects an Apple Silicon Mac and the pinned checkpoints in the local Hugging Face cache. The recorded run took about 4.3 hours on a Mac mini. Without the `t3_states.pt` files, `analyze.py` replaces `summary.json` with one that has no probe results, and `posthoc.py` stops. To redraw the figures from the saved results, run only `figures.py`.

`figures.py` uses the shared style in [figures/post-figures/primer_figures.py](../../figures/post-figures/primer_figures.py) and writes the post figures to `figures/post-figures/out/`.

## Limits

The third test does not show that a hidden state holds a value the model computed.

- The prompt-only baseline uses the hidden-state probes' weight penalty (`wd=1e-3`), which is too strong for its 85 features. [prompt_baseline.py](prompt_baseline.py) chooses the penalty and the feature layout by cross-validation on the training chains. It then reads the first computed value 91% of the time (30% in `surface_baseline.json`), the input to the last step 88% (41%) and the final answer 83% (31%). The best hidden-state probes reach 74%, 59% and 74%, so none of them beats the prompt alone. Ouro does compute the final answer on many chains, because it answers 61% of them correctly at 4 loops.
- 40 of the 300 test chains also appear in the training split, because `tasks.py` draws chains with replacement. Without them, most hidden-state probes read 4 to 10 points lower.

These checks were made after the run. `summary.json`, `surface_baseline.json` and the third figure keep the original baseline and split.

Prediction P1 (written answers at least 30 points above direct answers at 4 loops) held for Ouro and failed for Recurrent Llama 4, at 23.5 points. The second test scores 235 of the 240 preregistered chains, because `run.py` drops 5 whose step cannot be changed to another valid digit.
