# Ouro depth sweep

Do released looped models keep their answers when run far past the depth they were trained at?

The sweep runs 20 short clozes, ten facts and ten arithmetic results, through three checkpoints at many depths. Ouro-1.4B runs at 1 to 32 loops, with 4 as its trained depth. Huginn-0125 runs at 1 to 128 loops, with its training mean of 32 as the reference. Qwen2.5-1.5B, a regular model, runs its layers 8 to 21 one to eight times between its first and last seven layers, plain and with a damped arm that averages the state entering and leaving each extra pass. Each run decodes greedily up to eight tokens, and [prompts.py](prompts.py) scores the first answer as correct, wrong, repetitive or broken. The worker also keeps the last prompt token's state at every depth through 128, which gives the drift measure from loop 64 to 128. Huginn runs on three inference seeds. Ouro and Qwen are deterministic and reuse one run.

The post's figure `18_answer_depth.png` (Ouro, Huginn and plain Qwen at seed 17) is drawn by `figures/post-figures/figures.py` from [summary.json](summary.json). The post's numbers for these three models past their trained depth come from the same file.

The three checkpoints are pinned by commit in `CHECKPOINTS` in [adapters.py](adapters.py). The run used two Tesla T4 GPUs on Kaggle in FP16 with Transformers 4.55.0.

The design and predictions were written in [PREREGISTRATION.md](PREREGISTRATION.md) before measurement. Its session names and references to earlier result write-ups point into the original working tree and do not resolve here.

## Files

- `prompts.py`, the 20 clozes with their accepted answers, the depth grid and the scoring rubric
- `adapters.py`, uncached depth control for each checkpoint, with the pinned revisions
- `worker.py`, the per-model Kaggle run, with generations, raw states and a receipt
- `build.py`, writes `ouro-depth-sweep.ipynb`, which embeds the sources and runs the three workers on two T4s
- `audit.py`, rescores the archived generations and rebuilds `summary.json` with bootstrap intervals
- `reader.csv`, the blinded second-reader labels for each distinct prompt and completion
- `figure.py`, draws `answer-depth-grid.png` and `state-trajectories.png`
- `summary.json`, accuracy by model and depth, the drift comparisons, the run record and the second-reader audit

## Run

```sh
PYTHONPATH=../../common python build.py      # writes ouro-depth-sweep.ipynb
python worker.py ouro OUT                    # inside the notebook, one process per model
python audit.py ouro-depth-sweep-results.zip summary.json --review reader.csv
python figure.py ouro-depth-sweep-results.zip .
```

`build.py` imports `build_notebook.py` from its parent folder in the original working tree. That file now lives in [../../common/](../../common/build_notebook.py), hence the `PYTHONPATH`. `worker.py` needs a CUDA GPU. `audit.py` and `figure.py` need NumPy and Pillow, plus the results archive.

## Not included

- `ouro-depth-sweep-results.zip` (about 87 MB), the Kaggle output with every generation, raw state and receipt. It stays out because of its size, so `audit.py` and `figure.py` cannot be rerun from this folder.
- `kaggle-version-1.jpg`, a screenshot of the Kaggle run.
