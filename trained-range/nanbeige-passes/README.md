# Nanbeige passes

Does an agent model trained at two passes still write exact tool calls at one, three or four passes?

Nanbeige4.2-3B runs its 22 decoder blocks twice, with a separate cache slot for each pass. [model.py](model.py) sets `config.num_loops` to 1, 2, 3 or 4 on fixed weights, from a fresh cache each time. The test has 384 prompts. 192 are the courier-booking prompts of [retrieval/booking-calls](../../retrieval/booking-calls/), whose generator `w6_tasks.py` is a byte-identical copy of `tasks.py` there. 192 more, from [task_suite.py](task_suite.py), keep the same bookings but find an ID through one of three multi-step tasks: two label exchanges and a manifest, a ticket-to-seal-to-parcel-to-depot join, or ranking offers by carrier and capacity. The model writes the final call after the supplied tool replies, through its non-thinking chat template, and greedy decoding stops at the first nonblank line or 48 tokens. The W6 scorer counts a call as exact only if the line is valid JSON with the right tool name and both integer IDs.

The post's figure `16_nanbeige_depth_limit.png` shows the 192 courier prompts (`family=w6`, `condition=all`) of [results/estimates.csv](results/estimates.csv): 96 valid JSON answers and 36 exact calls at 2 passes, and none at 1, 3 and 4. The scorer reads only the first nonblank line. At 1 pass every courier answer opened with a Markdown code fence, and at 2 passes 96 of the 192 opened with prose, so those count as failures whatever followed. [results/depth-limit.png](results/depth-limit.png) covers both prompt families. `W6` in the code and data is the courier task of booking-calls.

The checkpoint, tokenizer and remote code are pinned to `b82e54bd609793562a75cbf9337970a93369eab5`. The run used two Tesla T4 GPUs on Kaggle in FP16 with Transformers 4.45.1. [results/provenance.json](results/provenance.json) records the Kaggle version, the archive hash and every source hash.

The design and predictions were written in [PREREGISTRATION.md](PREREGISTRATION.md) before measurement. Its session names and references to earlier result write-ups point into the original working tree and do not resolve here.

## Files

- `w6_tasks.py`, `task_suite.py`, the courier prompts, the multi-step prompts and the scorer
- `model.py`, loads the pinned checkpoint and decodes at a chosen pass count
- `reference_audit.py`, the cached against uncached and FP16 against FP32 logit checks
- `worker.py`, two of the four data seeds per T4, at all four pass counts
- `launch.py`, installs the pinned packages, runs both workers and packs the archive
- `build.py`, writes `nanbeige-passes.ipynb`, which embeds the sources and runs `launch.py`
- `audit.py`, checks the full prompt-by-depth grid and writes `estimates.csv` and `per-seed.csv`
- `figure.py`, draws `depth-limit.png`
- `prepare_evidence.py`, checks the archive against the executed revision and writes everything in `results/`
- `results/estimates.csv`, `results/per-seed.csv`, rates and paired contrasts with seed values and t intervals
- `results/format-diagnostics.csv`, how the failed lines start and stop at each pass count
- `results/reference-checks.csv`, the 40 logit checks run before the sweep
- `results/example.json`, one prompt with its outputs at each pass count

## Run

```sh
python build.py                    # rebuilds nanbeige-passes.ipynb
python launch.py                   # inside the notebook; calls worker.py 0 OUT and worker.py 1 OUT
python audit.py OUT/raw-0.jsonl OUT/raw-1.jsonl --out results
python figure.py results/estimates.csv --out results
python prepare_evidence.py nanbeige-passes-results.zip --source-revision SHA --out results
```

The committed notebook is the one that ran. It embeds earlier versions of `audit.py` and `figure.py`, so running `build.py` replaces those two cells with the current files. `launch.py` refuses to run without two T4 GPUs. `prepare_evidence.py` reads the sources at the executed revision with `git show` under `experiments/loop-transformer/nanbeige-passes`, a path in the original working tree, so it does not run in this repository. `figure.py` needs only Pillow and the saved `estimates.csv`.

## Not included

- `nanbeige-passes-results.zip` (about 27 MB), the Kaggle output with every generation, the saved logits and the worker logs. It stays out because of its size, so `audit.py` cannot be rerun from this folder.
