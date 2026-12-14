# Reread intervention

On fixed weights, is re-reading the input what keeps a looped model's state stable? Remove it from a model trained with it, and add it to a model trained without it.

The run has two treatments. Recurrent Llama 4 runs unchanged through loop 8, then from loop 9 its core adapter receives zeros in place of the prelude output, beside an intact control with the same inputs and seeds. Ouro-1.4B receives `h + αE` before every pass, where E is its own starting embeddings, for α of 0, 0.05, 0.1, 0.25 and 0.5. Each arm repeats three earlier measurements. The 0.1% state change of [growth-and-break](../growth-and-break/) runs on its 100 prompts to loop 64. The full donor swap of [question-swap](../question-swap/) runs on its 300 recipients per model. The 20 clozes of [ouro-depth-sweep](../ouro-depth-sweep/) run at depths 1 to 64.

The post's figure `24_reread_growth.png` is a copy of [growth.png](growth.png) without its drawn title. The post's numbers for removing and adding the input come from [summary.json](summary.json): growth from loop 8 to 64 in the cut Llama arm, swap recovery at 0 of 300 after the cut, and Ouro's growth at loop 64 for each α.

The checkpoints are pinned in `../growth-and-break/models.json`: Ouro-1.4B at `574fa66cb8bf5abdc979642d01cf2b79b16bfab1` and Recurrent Llama 4 at `c466903f9ab35d827438d6a3fffcca95c47a5c1e`. The run used a Mac mini (Apple M6, 32 GiB) on MPS, offline, one checkpoint at a time.

The design and predictions were written in [PREREGISTRATION.md](PREREGISTRATION.md) before measurement. Its session names and references to earlier result write-ups point into the original working tree and do not resolve here. Its links to the growth-and-break and question-swap preregistrations do resolve.

## Files

- `common.py`, the arms, the α doses, the depth grid and the paths to the three sibling folders
- `worker.py`, the `growth-gate`, `swap-gate`, `growth` and `behavior` stages for `ouro` or `llama4`
- `behavior.py`, the depth-grid decoding and the full donor swap
- `audit.py`, checks the gates, prompt identities and denominators and recomputes every endpoint into `summary.json`
- `figures.py`, draws `growth.png` and `france-tokens.png`
- `measurements.zip`, the raw rows of every arm (growth, swap and depth) with gate results and receipts
- `summary.json`, per-arm growth curves, swap recovery, cloze accuracy, the France token trace and the decisions

## Run

```sh
python worker.py growth-gate ouro
python worker.py swap-gate ouro
python worker.py growth ouro
python worker.py behavior ouro          # the same four stages for llama4
python audit.py measurements.zip summary.json
python figures.py summary.json .
```

`worker.py` expects an Apple Silicon Mac and the pinned checkpoints in the local Hugging Face cache, writes to `raw/`, and checks the preregistration with `git show` at a commit of the original working tree, so it does not run here unchanged. `audit.py` and `figures.py` need NumPy and Matplotlib and read the saved archive.

The scripts read three sibling folders by relative path: `../growth-and-break/` (adapter, `models.json`, `prompts.jsonl`, measurement code), `../question-swap/` (gates, measurement code and `question-swap-results.zip` for the archived P2 screen) and `../ouro-depth-sweep/` (`prompts.py` and the depth worker). All three are in this repository at those paths.
