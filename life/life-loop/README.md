# Life loop

Can one shared block learn Conway's Game of Life and keep advancing a board past the depth it was trained on, and how does it compare with eight separate layers?

Each 16×16 board wraps at its edges, and each of its 256 cells is one token. A cell attends only to its 8 neighbors. One pass of the block advances the whole board by one generation. The looped model runs one block T times to predict generation T. The regular model stores eight copies of the block with separate weights and runs each once. The post's Life snippets quote `LifeTransformer` and `LocalBlock` in [train.py](train.py).

The design and predictions were written in [PREREGISTRATION.md](PREREGISTRATION.md) before training. Its links to result write-ups point into the original working tree and do not resolve here.

## Files

- `train.py`, the Life board generator, the block and the five training arms
- `measure.py`, the frozen evaluation that saves every board and exit
- `run.py`, the Kaggle driver that trains and evaluates each seed and arm
- `life-loop-results.zip`, the Kaggle output: checkpoints, saved predictions, training logs and a manifest with the hashes of the source files that ran

The recorded run also trained a sixth, gated arm, in which a learned gate scaled each block update. The post does not report it, so its code is removed from `train.py`, `run.py`, `audit.py` and `supporting.py`, and its entries are removed from `summary.json`. Its checkpoints remain in `life-loop-results.zip`, whose `source/` copies of `train.py` and `run.py` still include it, and `audit.py` skips them. `measure.py` is byte-identical to its archived copy. The preregistration still describes six arms.

The Kaggle notebook, the CPU audit and the figures:

- `build_notebook.py`, packs the pinned source files into the Kaggle notebook `life-loop.ipynb`
- `audit.py`, checks the archive against its manifest and rescores the saved predictions on CPU into `summary.json`
- `summary.json`, per-fit scores, generation alignment, glider and rule-table results, and seed aggregates
- `supporting.py`, draws `generation-alignment.png` and `training-recipes.png` from `summary.json`
- `animate.py`, draws `life-loop.gif`, the glider read out by the looped and regular final-loss models

Not included: `kaggle-version-1.jpg`, a screenshot of the Kaggle run page.

## Run

`run.py` expects a Kaggle notebook with two Tesla T4 GPUs and Internet enabled, and writes `/kaggle/working/life-loop-results.zip`.

```sh
python run.py --source-commit <40-character commit SHA>
```

The SHA is recorded in the output manifest. The recorded run used 24a3843f379f525211beb8c75cfe9a063277cae2 of the original working tree.

The audit and figures run on CPU and need only NumPy and Pillow:

```sh
python audit.py life-loop-results.zip summary.json --repo <original working tree>
python supporting.py summary.json .
python animate.py life-loop-results.zip life-loop.gif
```

`audit.py` compares the four source files in the archive with `git show` of the pinned commit under `experiments/loop-transformer/life-loop/`, so `--repo` must point at a checkout of the original working tree. `build_notebook.py` reads the same Git objects and loads its packer from `../maze-recipes/build_notebook.py`, a maze experiment that is not included in this repository, so the builder does not run here. `life-loop.ipynb` holds the sources as they ran, gated arm included. `audit.py` checks the archived copies against the pinned commit, so it checks the code that ran rather than the edited files here.
