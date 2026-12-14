# Contrast figures

Before any control, how different do looped and regular models look on early readouts and on extra depth?

This folder rebuilds two first-pass contrast figures from archived runs. `early-readout.png` shows how often a model's top next token at three-quarters depth matched its final top token on 192 held-out passages. The looped models agreed 98.2% (Recurrent Llama, loop 3 of 4) and 84.6% (Ouro-1.4B, loop 3 of 4) of the time. The regular models agreed 11.9% (regular Llama, layer 12 of 16) and 20.2% (Qwen2.5-1.5B, layer 21 of 28). These are the numbers in the first bullet of the post's "Results that did not hold up" section. The regular models were read with their final-layer head, and [loop-words](../loop-words) repeats the comparison with a trained reader for every model.

`extra-depth.png` puts the maze and language extra-depth results side by side. The looped maze model lost 0.092 path F1 from 4 to 16 loops, and the regular maze model with a repeated layer lost 0.546 from 8 to 32 passes. On 20 prompts, Ouro-1.4B answered 19 correctly at 4 loops and 17 at 16. `design-studies/` holds two alternate layouts that were not used.

No model runs here. `build.py` recounts every rate from the raw archives and stops if a rate disagrees with the archived summaries.

## Files

- `build.py`, reads the archived inputs at a fixed commit and writes `audit.json` and the figures
- `readouts.py`, recomputes the four readout agreement rates from token IDs
- `maze.py`, recomputes maze path F1 at the trained and extended depths
- `language.py`, recounts Ouro, Qwen and Huginn completions at each depth
- `figures.py`, `designs.py`, draw the figures and the design studies
- `audit.json`, every recomputed rate, per-seed value and the Git blob of each input
- `early-readout.png`, `extra-depth.png`, `design-studies/*.png`

## Run

```sh
python build.py --out .
```

`build.py` reads its inputs with `git cat-file` at commit `436e3b66` of the original working tree, so it runs only inside that repository. Its inputs were the `highlighter-scale`, `maze-film`, `maze-recipes` and `ouro-depth-sweep` archives and four private result write-ups. `highlighter-scale` is in [did-not-hold/highlighter-scale](../highlighter-scale), with its results archive. `maze-film` is in [one-rule/maze-film](../../one-rule/maze-film), `maze-recipes` is in [one-rule/maze-recipes](../../one-rule/maze-recipes) and `ouro-depth-sweep` is in [trained-range/ouro-depth-sweep](../../trained-range/ouro-depth-sweep), without their large results archives. `audit.json` records the blob hash of every input.
