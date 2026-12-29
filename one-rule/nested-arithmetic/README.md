# Nested arithmetic

Does a looped Transformer trained on expressions nested up to 4 deep evaluate deeper expressions by running more loops?

`task.py` generates prefix expressions with three operators, `[MIN`, `[MAX` and `[SM` (sum modulo 10), and one target digit for the whole expression. Both models train on depths 1 to 4 in four seeds (1729 to 1732). The looped model repeats two layers, trains at 1 to 6 loops with a loss after every loop, and is scored at loops 1 to 12. The regular model has eight distinct layers and one loss at the end. Both are tested on 192 new expressions at each depth from 1 to 10. A linear probe per loop also reads the digit at each closing bracket, to test whether a subexpression first becomes readable at the loop equal to its height.

This folder backs the post's sentence that on nested arithmetic deeper than training, eight regular layers beat twelve loops by 4.7 points. On depths 5 to 8 the looped model scored 38.12% at 12 loops and the regular model 42.84%, and the regular model led in all four seeds. Neither model learned `[SM`, even at depth 1, where they scored 9.2% (looped) and 9.9% (regular) and guessing gives 10%. The comparison therefore rests on `[MIN` and `[MAX`. The post has no figure from this folder.

The fits ran sequentially on the Mac CPU in FP32 with four threads.

The design and predictions were written in PREREGISTRATION.md before measurement. Its session names and references to earlier result write-ups point into the original working tree and do not resolve here.

## Files

- `task.py`, the expression generator, tree labels and data splits
- `model.py`, the looped and regular Transformers and the linear probe
- `run.py`, the gate, training and measurement phases, writing to `raw/`
- `measure.py`, root accuracy at every loop and the per-loop bracket probes
- `audit.py`, rebuilds `summary.json` and `node-readability.csv` from `raw/`
- `summary.json`, accuracy by depth, loop and seed, and the probe results
- `node-readability.csv`, the first readable loop of every bracket position
- `nested-arithmetic-results.zip`, the `raw/` tree with weights, predictions, probes and step logs for all eight fits

## Run

To audit the saved run:

```sh
unzip nested-arithmetic-results.zip 'raw/*'
python audit.py --raw raw --out .
```

To run it again, start from a folder without `raw/`:

```sh
python run.py gate
python run.py train
python run.py measure
```

`run.py` records the current Git commit and checks the source digests saved by the gate. The gate also reads a marker file from the original Mac, `~/.venvs/loop-mac/READY`, and stops without it.

This folder does not read other folders.
