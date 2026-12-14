# Loop MoE rules

When a small looped MoE applies one local rule per loop, do its experts follow the rule case or the loop number, and which router design holds up past the trained depth?

`cell.py` trains small looped models from scratch on two tasks: Life on 16×16 boards (trained at 8 loops) and binary addition with carries propagated one position per loop (12-bit numbers, 13 loops). Each model has width 64 and two blocks per loop. The MoE layers have 16 experts and route each token to 2. Five arms differ only in the feed-forward layer and router: `dense`, `shared` (one router per block), `per-loop`, `loop-index` (the router also sees the loop number) and `input` (the router also sees the input embedding). Each task and arm runs four seeds.

E5 records each token's top-1 expert in the `shared` models and measures normalized mutual information (NMI) with the rule case and with the loop number. This backs the post's claim that the experts followed the rule case, not the loop number. E6 scores exact boards up to generation 64 and exact sums up to 192 bits. This backs the claim that routers seeing the loop number extrapolated worst. `rule-table.png` is the image `43_rule_table.png` in the post's image folder, byte for byte. The current post does not show it.

The design and predictions were written in PREREGISTRATION.md before measurement. Its session names and references to earlier result write-ups point into the original working tree and do not resolve here.

## Files

- `cell.py`, the whole Kaggle notebook as one cell: data generation, models, training, E5 and E6, one task per T4
- `e5-life.json`, `e5-add.json`, one row per arm and seed with loss, exact accuracy by loop or by bit width, and E5 rule tables for the `shared` arm
- `plot.py`, draws the two figures from the JSON files beside it
- `router-depth.png`, exact accuracy past the trained depth for each arm
- `rule-table.png`, rule case × expert heatmaps and NMI values

## Run

Paste `cell.py` into a Kaggle notebook with GPU T4 ×2 and run it. It uses the PyTorch and scikit-learn in Kaggle's image and writes `e5-life.json` and `e5-add.json` to `/kaggle/working`. Then draw the figures locally:

```sh
python plot.py
```

`plot.py` needs only NumPy and Matplotlib. The code reads no other folder.
