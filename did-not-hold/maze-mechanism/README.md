# Maze mechanism

Does each loop of the looped maze model run one step of a search, or only something that looks like one?

This study reuses the frozen two-block looped and eight-block regular maze models from [one-rule/maze](../../one-rule/maze), seeds 1729 to 1731, and changes no weights. `probes.py` fits linear readers on hidden states after each block to read path distance from the start. Readers from the looped model transferred across depths better than the regular model's. The label was easy to fake, though. Counting horizontal and vertical steps to the start while ignoring every wall scored 96.8% on it. In the one-step test, each block is applied once to a board with a start marker. An untrained looped network gave the same result as the trained one. These are the controls in the seventh bullet of the post's "Results that did not hold up". `cone_stop.py` adds a wall-patch test of how far a change spreads per block and a test of stopping when the state stops changing.

The figures are `probe-transfer.png`, `wall-influence.png`, `state-change.png` and `frontier-frames.png`. All inference ran on Kaggle T4s in FP32. The checkpoint archive's SHA-256 is `04b974b19cf7bec718e9e3461be89dea954f61598d730b0a6811a93ec8b618e3`.

The design and predictions were written in [PREREGISTRATION.md](PREREGISTRATION.md) before measurement, with details in [probes_protocol.md](probes_protocol.md) and [cone_protocol.md](cone_protocol.md). Its session names and references to earlier result write-ups point into the original working tree and do not resolve here.

## Files

- `probes.py`, probe transfer across depths and the isolated one-block test
- `cone_stop.py`, the wall-patch and convergence-stopping measurements
- `run.py`, runs both on the two Kaggle GPUs from the checkpoint archive
- `build_notebook.py`, bundles the code and the maze model source into `maze-mechanism.ipynb`
- `audit.py`, `probes_audit.py`, `cone_audit.py`, verify the results archive and rebuild `summary.json` without PyTorch
- `figures.py`, draws `probe-transfer.png`, `state-change.png` and `wall-influence.png`
- `frontier_frames.py`, redraws the original study's probe masks on one board as `frontier-frames.png`
- `summary.json`, every estimate with bootstrap intervals

## Run

Import `maze-mechanism.ipynb` into a private Kaggle notebook with two T4s and Internet on. Attach the maze checkpoint archive and set `CHECKPOINT_ZIP` in the first code cell to its path. The run writes `maze-mechanism-results.zip`. Then, with NumPy and Pillow:

```sh
python audit.py maze-mechanism-results.zip --input ../../one-rule/maze/evidence/maze-results.zip --output summary.json
python figures.py maze-mechanism-results.zip
python frontier_frames.py --archive ../../one-rule/maze/evidence/maze-results.zip
```

`audit.py`, `frontier_frames.py` and `build_notebook.py` read the maze folder by its old relative path `../maze/` for `evidence/maze-results.zip`, `data.py` and `train.py`. That folder is now [one-rule/maze](../../one-rule/maze). Pass `--input` and `--archive` as above. `audit.py` also reads `../maze/data.py` and `build_notebook.py` reads `../maze/data.py` and `../maze/train.py` with no option to override, so they need a `maze` folder or link beside this one.

Not included: `maze-mechanism-results.zip` (27 MB) because of its size, and `kaggle-version-1.jpg`, a Kaggle screenshot. `audit.py` and `figures.py` need the results archive.
