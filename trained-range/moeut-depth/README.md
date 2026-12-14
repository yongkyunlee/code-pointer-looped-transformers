# MoEUT depth

Does MoEUT, a looped mixture-of-experts model that reads its input once, break past its trained depth like Ouro?

MoEUT C4-244M and C4-1.04B were trained at 9 passes through their shared layers. [worker.py](worker.py) extends each model's layer list with references to the same modules and runs it at 1×, 1.5×, 2× and 4× that depth, so 9, 13.5, 18 and 36 passes. At each depth it measures C4 validation loss over 960 windows, greedy answers to the 20 clozes of [ouro-depth-sweep](../ouro-depth-sweep/), the overlap between each visit's expert set and the previous visit's on 100 fixed passages, and the growth of a 0.1% state change on the 100 prompts of [growth-and-break](../growth-and-break/). A gate first checks that native loss and logits match the earlier [moeut-routes](../../experts/moeut-routes/) run.

The post's statement that MoEUT broke past its trained depth, with its loss undefined at 4 times that depth, comes from [summary.json](summary.json). Loss rose at 1.5× and 2× on both sizes. At 4× some logits were nonfinite, so the loss is marked undefined. The post has no figure from this folder.

The checkpoints, training code, tokenizer and C4 shard are pinned by SHA-256 in `spec.py` of moeut-routes. [k1-logit-hashes.json](k1-logit-hashes.json) holds that run's native logit hashes for the gate. The run used two Tesla T4 GPUs on Kaggle, one model per GPU, and [kaggle-run.json](kaggle-run.json) records the version, runtime and archive hash.

The design and predictions were written in [PREREGISTRATION.md](PREREGISTRATION.md) before measurement. Its session names and references to earlier result write-ups point into the original working tree and do not resolve here. Its link to `../moeut-routes/` now resolves at `../../experts/moeut-routes/`.

## Files

- `worker.py`, the gate and the depth sweep for one model on one T4
- `launch.py`, fetches the pinned assets, gates both GPUs, runs both models and packs the archive
- `build.py`, writes `moeut-depth.ipynb` from these files and the shared files it copies in
- `kernel-metadata.json`, the Kaggle notebook settings
- `audit.py`, checks the archive and recomputes `summary.json`
- `figures.py`, draws `answer-depth-grid.png` and `expert-overlap.png`
- `summary.json`, per-model gate, loss and answers by depth, growth, expert overlap and the preregistered checks
- `kaggle-run.json`, `kaggle-v1-log.txt`, the Kaggle run record and its log

## Run

```sh
python build.py                                  # writes moeut-depth.ipynb
python launch.py                                 # inside the notebook; calls worker.py per phase and model
python audit.py moeut-depth-results.zip summary.json
python figures.py summary.json .
```

`build.py` and `audit.py` read three sibling folders by relative path. `../growth-and-break/` (`measure.py`, `prompts.jsonl`) and `../ouro-depth-sweep/` (`prompts.py`) are in this repository at those paths. `../moeut-routes/` (`spec.py`, `corpus.py`, `route_hooks.py`, `moeut_loader.py`, `measure.py`, `launch.py`, `bootstrap.py`, `prompts.jsonl`, `data-sha256.json`) now lives at [../../experts/moeut-routes/](../../experts/moeut-routes/), so update `K1` in `build.py` before running either script. `audit.py --tokenizer PATH` also replays the decoded text with the pinned SentencePiece model. `figures.py` needs only `summary.json`.

## Not included

- `moeut-depth-results.zip` (about 20 MB), the Kaggle output with raw loss, answer, route and growth records. It stays out because of its size, so `audit.py` cannot be rerun from this folder.
