# Growth and break

Does a small change to a looped model's carried state shrink or grow over later loops, and does the loop where it starts growing predict where the model loses its answers?

After the first loop, `inject` in [measure.py](measure.py) adds a random Gaussian direction to the carried state at every real token position. Its Frobenius norm is 0.1% of the state's norm. `growth` then runs the changed state and an unchanged copy side by side to loop 64 and records the distance between them after every loop. Each of the 100 prompts in [prompts.jsonl](prompts.jsonl) has its own fixed direction seed. The post reports the geometric mean of the distances, divided by the distance right after the change, across those prompts. On 10 of the prompts, `growth` also follows the same direction with Jacobian-vector products as a check on the finite runs.

The ten checkpoints are pinned by commit in [models.json](models.json). Dory and Nanbeige stop at loop 4.

The design and predictions were written in [PREREGISTRATION.md](PREREGISTRATION.md) before measurement. Its session names and references to earlier result write-ups point into the original working tree and do not resolve here.

## Files

- `measure.py`, the change, the numerical gate and the paired clean and changed runs
- `adapter.py`, one loop of each model's shared core with its carried state exposed
- `native.py`, pinned offline loading of each checkpoint
- `worker.py`, the per-model run on Apple MPS in FP32, with receipts
- `answers.py`, `clozes.py`, clean greedy answers at increasing depth and their scorer
- `audit.py`, rebuilds `summary.json` from the results archive without a GPU
- `summary.json`, per-model curves with bootstrap intervals, crossings and answer breaks
- `growth-and-break-results.zip`, every raw distance, gate result and receipt, plus the source that ran and a SHA-256 manifest

The source files and `summary.json` are byte-identical to the copies in the results archive.

## Run

```sh
python worker.py llama4 gate
python worker.py llama4 growth
python worker.py llama4 break
python audit.py growth-and-break-results.zip /tmp/summary.json
```

`worker.py` expects an Apple Silicon Mac and the pinned checkpoints in the local Hugging Face cache, and writes to `raw/MODEL/`. `audit.py` needs only NumPy. It reads the archive, not a new `raw/` folder. The break depths of Ouro, the regular Llama and Nanbeige are fixed markers from earlier runs, set in `ORIGINAL` at the top of `audit.py`, so a new `break` run of those models does not change the summary.

