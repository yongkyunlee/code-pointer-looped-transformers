# Loops vs written steps

Do more loops let a model skip writing its steps, make written steps matter less, or hide the steps it does not write?

The task is a chain of single-digit variables, `a=4, b=a+3, c=b-2, ...`, built by [tasks.py](tasks.py), and the question asks for the last value. [run.py](run.py) runs three tests on Ouro-1.4B, Recurrent Llama 4 and the regular Llama sibling. The first compares direct answers at several loop counts with answers after written steps. The second writes the steps with one wrong value and checks whether the answer follows the writing or the problem. The third records the last prompt token's hidden state after every loop or layer and fits linear probes for values the model never wrote.

This backs the post's section on loops and written reasoning, and its figures `44_loops_vs_written.png`, `45_corrupted_steps.png` and `46_hidden_step_probes.png`. They are copies of `side-by-side.png`, `corrupted-steps.png` and `hidden-step-probes.png`. The prompt-only probe baseline the post compares against comes from [posthoc.py](posthoc.py), which was added after the run.

The checkpoints are pinned by revision in [models.json](models.json). Only `ouro`, `llama4` and `regular` are used. The loop counts and item counts for each test are in [config.json](config.json).

The design and predictions were written in [PREREGISTRATION.md](PREREGISTRATION.md) before measurement. Its session names and references to earlier result write-ups point into the original working tree and do not resolve here. `PREREGISTRATION.sha256` holds the SHA-256 of `PREREGISTRATION.md`, `config.json`, `tasks.py` and `run.py`, recorded before any scored run.

## Files

- `tasks.py`, the chain generator and the direct, written and corrupted prompt formats
- `run.py`, the gate, pilot and three tests, one model and stage per process
- `run_all.sh`, the order used for the scored run
- `analyze.py`, the preregistered predictions and probes; writes `summary.json`
- `posthoc.py`, the prompt-only probe baseline and probe accuracy by chain length; writes `surface_baseline.json` and `probe_by_k.json`
- `figures.py`, draws the three PNGs from `summary.json` and `surface_baseline.json`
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

`run.py` takes a model (`ouro`, `llama4`, `regular`) and a stage (`gate`, `pilot`, `side`, `t2`, `t3`). `run_all.sh` runs `side`, `t2` and `t3` for all three models with `~/.venvs/loop-mac/bin/python`. It expects an Apple Silicon Mac and the pinned checkpoints in the local Hugging Face cache. The recorded run took about 4.3 hours on a Mac mini. Without the `t3_states.pt` files, `analyze.py` skips the probes and `posthoc.py` stops.

`figures.py` imports `primer_figures` from `../post-figures/` and copies each PNG into that module's post image folder. That module now lives at [figures/post-figures/primer_figures.py](../../figures/post-figures/primer_figures.py), so `figures.py` does not run from this folder as is.
