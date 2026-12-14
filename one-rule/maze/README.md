# Maze extrapolation

Does a looped Transformer trained on 9×9 mazes solve bigger mazes when it runs more loops?

Every model marks the shortest path on randomized spanning-tree mazes, one token per cell. The looped model runs the same two blocks four times in training. The regular model runs eight distinct blocks. Both train on 9×9 boards and are tested on 128 new 9×9 and 17×17 boards in each of three seeds (1729 to 1731). Exact accuracy needs every cell to match the path. Path F1 gives partial credit. The run also trains a narrower 8-block model and a 32-block regular model on the first seed, and tests the regular model with extra copies of block five at test time.

This folder backs the post's maze paragraph: 98.7% exact on 9×9 for both models, 20.3% to 25.0% exact on 17×17 from 4 to 16 loops while path F1 fell from 0.803 to 0.596, and 56.3% for the 32-layer regular model. The post has no maze figure.

The run ran on Kaggle with two T4 GPUs. It generates its mazes and needs no external data.

## Files

- `data.py`, the maze, intervention and island generators
- `train.py`, the cell Transformer and one fit (`--kind tied|untied|narrow|deep`)
- `evaluate.py`, held-out paths, cross-depth readers, interventions and figures
- `run.py`, the Kaggle driver for all seeds and arms
- `build_notebook.py`, packs the sources into `maze-extrapolation.ipynb`
- `audit.py`, checks checkpoint hashes and computes paired intervals from the unpacked results
- `post_figure.py`, `distance_figure.py`, the board-zero figure and the exact-by-path-length figure
- `build_demo.py`, `demo_template.html`, `inference.js`, the offline maze explorer
- `evidence/`, `maze-results.zip` (checkpoints, source, per-maze scores, figures), `paired-audit.json`, the explorer page and the figures
- `inkling/`, an unfinished side sweep of the `TML-d24-varloop-research` GGUF model on text mazes at 1 to 5 passes. `replies.jsonl` holds 112 of the planned 160 replies. The post does not use it.

## Run

```sh
python build_notebook.py
python audit.py /path/to/unpacked/maze-results
python post_figure.py /path/to/unpacked/maze-results maze-extrapolation.png
python distance_figure.py /path/to/unpacked/maze-results maze-distance.png
python build_demo.py /path/to/demo-input.json maze-explorer.html
```

Import `maze-extrapolation.ipynb` into Kaggle, select GPU T4 ×2 and run all cells. It writes `/kaggle/working/maze/`. Unpack `evidence/maze-results.zip` for the other commands. `audit.py` needs NumPy. `build_demo.py` needs Node.js and checks both models against the saved reference logits before writing the page.

Other folders read this one by its old relative path `../maze/`. `one-rule/maze-recipes` imports `data.py` and reads `evidence/maze-results.zip`, which works as is. `did-not-hold/maze-mechanism` reads the same files through `../maze/`, which now resolves to `did-not-hold/maze`. Point it at `../../one-rule/maze/` instead.

Not included: the Kaggle version screenshot `evidence/kaggle-version-1.jpg`.
