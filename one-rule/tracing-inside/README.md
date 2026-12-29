# Tracing inside

Does the looped tracing model follow one hop of the chain per loop, or does it use another algorithm that fits the same targets?

The Kaggle run in [practical-tracing](../practical-tracing/) kept scores but no weights. `train.py` refits eight of its models on the Mac CPU with the unchanged `tracing.py`: both models, seeds 17 and 29, banks of 16,384 and 262,144 programs. `analyze.py` then takes four views. It measures the attention from the question onto each line of its chain at every loop, probes each line's state for the node 1 to 8 hops down its chain, copies an edited line's state into the run after each loop, and runs 9- to 16-hop chains for 16 loops.

This folder backs the post's statement that one attention head put 79% to 96% of the question's attention on the line due at each loop, while the regular model did so only in layers 1 and 2. Those are the seed-17 models trained on 16,384 programs. On 16-hop chains the looped staircase holds through loop 9 and fades. Post figure `24_tracing_attention.png` is drawn from `summary.json` by [figures/post-figures/primer_figures.py](../../figures/post-figures/primer_figures.py).

The design and predictions were written in PREREGISTRATION.md before measurement. Its session names and references to earlier result write-ups point into the original working tree and do not resolve here.

## Files

- `train.py`, refits one model and saves its weights and scores (`python train.py SEED SIZE ARM`)
- `run_fits.sh`, runs the eight refits four at a time
- `analyze.py`, the four views on every saved model, written to `summary.json`
- `figure.py`, draws `tracing-attention.png` from `summary.json`
- `summary.json`, all four views for all eight models
- `weights/*.json`, the training receipt and hop scores of each refit
- `tracing-attention.png`, the same view for the seed-17 models trained on 262,144 programs

## Run

```sh
python figure.py 17-262144-looped 17-262144-regular   # redraws tracing-attention.png from summary.json
./run_fits.sh                                         # refits all eight models
python analyze.py                                     # replaces summary.json
```

`run_fits.sh` calls a Python interpreter at `~/.venvs/loop-mac/bin/python`. Change `PY` to your own interpreter. `analyze.py` reads `weights/*.pt`, which is gitignored, so run all eight refits first. It replaces `summary.json` with only the models it finds. `figure.py` needs only `summary.json`. With no arguments it draws the seed-17 looped model at 16,384 programs and the seed-17 regular model at 262,144.

`train.py` and `analyze.py` import `tracing.py` from `../practical-tracing/`, which resolves to `one-rule/practical-tracing/` here.
