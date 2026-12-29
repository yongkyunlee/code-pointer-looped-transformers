# MoEUT router signals

Can MoEUT's router tell a token when to stop, how often does a looped MoE ask again for an expert it already used, and do expert sets record the text domain or the pass?

`cell.py` runs three measurements on MoEUT 244M and 1.04B at their native 9 passes. E2 reads five per-token router signals after every pass (top-1 probability, mean gate weight, gate margin, gate entropy and route overlap with the previous pass) and sweeps exit thresholds on 32 C4 validation windows, against fixed-pass exits and an oracle. E3 replays each model's expert requests in decode order through a least-recently-used cache holding 5% to 80% of the stored MLP experts, and runs the same simulation on two regular MoEs, Granite-3.1-1B-A400M and OLMoE-1B-7B-0924. E4 fits logistic regressions that predict the domain (prose, Python, JSON, math) or the pass from each token's expert set.

E3 backs the post's claim that a 5% cache served about half of MoEUT's expert requests while the regular MoEs hit none. `expert-cache.png` is an earlier drawing of the post's figure `29_expert_cache.png`, which [figures.py](../../figures/post-figures/figures.py) draws from the same data. The post does not report E2 or E4. In E2, no router signal beat the best fixed pass on 244M. On 1.04B, gate entropy met the registered criterion by 0.04 passes (8.96 against 9).

Checkpoints, training code, C4 shard and tokenizer use the same pins as [moeut-routes](../moeut-routes/spec.py). The gate requires the native NLL of validation windows 0 and 1 to equal archived values from an earlier run, which are written into `cell.py`.

The design and predictions were written in PREREGISTRATION.md before measurement. Its session names and references to earlier result write-ups point into the original working tree and do not resolve here. Its link to `../moeut-depth` does not resolve either, because that run is not part of this repo.

## Files

- `cell.py`, the whole Kaggle notebook as one cell: environment setup, data preparation, one MoEUT worker per T4 and the regular-MoE cache runs
- `e2-244M.json`, `e2-1040M.json`, per-checkpoint gate values and E2, E3 and E4 results
- `e3-regular.json`, cache results for Granite and OLMoE. `cell.py` took the latest commit of both at run time, and this file records them
- `plot.py`, draws `expert-cache.png` from the JSON files beside it
- `expert-cache.png`, hit rate against cache size, and distinct experts per token

## Run

Paste `cell.py` into a Kaggle notebook with GPU T4 ×2 and Internet on, and run it. It installs PyTorch 2.3.1 and Triton 2.3.1 in a separate environment for MoEUT, downloads the pinned release and the GSM8K test split, and writes `e2-244M.json`, `e2-1040M.json` and `e3-regular.json` to `/kaggle/working`. Then draw the figure locally:

```sh
python plot.py
```

`plot.py` needs only NumPy and Matplotlib. The code reads no other folder.
