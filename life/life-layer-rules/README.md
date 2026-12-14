# Life layer rules

Does every layer of a regular Life model apply the same rule as the looped block, and can a regular layer work at a depth other than its own?

[analyze.py](analyze.py) loads the 40 checkpoints from [life-small-banks](../life-small-banks/): four seeds, banks of 4, 8, 16, 32 and 64 boards, looped and regular. It runs each model on 1,024 fresh random boards and builds a rule table for every layer: the next state it gives for each cell state and live-neighbor count. A cell counts for layer k only when the readout after layer k-1 is right on that cell and its eight neighbors. For each regular model it also moves every layer to every other depth and counts exact boards. Before measuring, each model must reproduce the generation-8 counts in the life-small-banks summary on the original 64 test boards.

The rule tables back the post's claim that at 64 boards all eight regular layers apply the Life rule, while at 4 boards one deep regular layer per seed breaks it (`28_life_layer_rules.png`). The swap matrices of the 64-board models back the 171 of 224 moves that got 0 of 1,024 boards right.

[state_split.py](state_split.py) splits each hidden state into the direction the output head reads and the rest, on the 512 boards of [layer_views.py](layer_views.py), for the 64-board models. Its `state-split.json` is the data for the post's `15_state_split.png` and `54_hidden_states.png`, which [figures/post-figures/primer_figures.py](../../figures/post-figures/primer_figures.py) draws. That script also draws `28_life_layer_rules.png` from `summary.json`.

## Files

- `analyze.py`, the per-layer rule tables, the layer-swap matrices and the replay check; writes `summary.json`
- `figure.py`, draws `life-layer-rules.png` and `layer-swap.png` from `summary.json`
- `layer_views.py`, for the 4- and 64-board models, the hidden-state format each layer writes and the neighbors it attends to; writes `views.json`, `hidden-state-colors.png` and `neighbor-attention.png`
- `state_split.py`, the output-head direction against the rest of the state at each depth; writes `state-split.json`
- `summary.json`, `views.json`, `state-split.json`, the saved results

## Run

```sh
python analyze.py
python figure.py summary.json --seed 17
python layer_views.py
python state_split.py
```

All four run on CPU and need PyTorch, NumPy and Matplotlib. They take no GPU. `analyze.py` writes `summary.json` beside itself unless `--out` is given.

The scripts read the checkpoints, `summary.json`, `design.py` and `train.py` from `../life-small-banks/`. That folder is [life/life-small-banks](../life-small-banks/) in this repo, so the paths resolve as is.
