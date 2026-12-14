# Fine-tune keeps dial

After a Recurrent Llama is fine-tuned on short pointer chains at four passes, do more passes improve its answers on longer chains?

Each prompt is a table of twelve letter edges that form one cycle, followed by "Start at X, take N steps". The models are fine-tuned with LoRA (rank 16) on 1,024 examples at 1 to 4 hops with letters A to M, in three training seeds (61011 to 61013). The test uses unseen letters N to Z at 1 to 8 hops, scored on the top token over the full vocabulary at 1, 2, 4, 8, 16 and 32 passes. The primary contrast is Recurrent Llama 4's change on six-hop questions from four to eight passes. The regular Llama sibling repeats its middle six layers for the same pass counts.

This folder backs the post's pointer-chain result. Fine-tuned on 1 to 4 hops, Recurrent Llama 4 stayed near chance on six-hop chains, 9.6% at four passes and 9.4% at eight. Chance is 8.3%, one of twelve symbols. Fine-tuning still raised one- to four-hop accuracy at four passes from 11.72% to 51.04%. The post has no figure from this folder. `llama4-heatmap.png` and `regular-heatmap.png` show accuracy by hops and passes.

The three checkpoints are pinned by commit in [models.json](models.json): Recurrent Llama 4, Recurrent Llama 32 (also fine-tuned at four passes) and the regular Llama. The layer schedule is copied into `m0_sibling.py` from `sibling_adapter.py` in [methods/mac-setup](../../methods/mac-setup/). Runs used one Apple Silicon GPU through MPS in FP32 with math SDPA.

The design and predictions were written in PREREGISTRATION.md before measurement. Its session names and references to earlier result write-ups point into the original working tree and do not resolve here.

## Files

- `data.py`, freezes the pointer tables and checks tokenizer boundaries for all three models
- `m0_sibling.py`, the Llama sibling layer schedules
- `worker.py`, the gate, zero-shot and trained stages for one model and seed, with the LoRA `attach` function
- `run.py`, runs all stages in order with resumable receipts in `raw/`
- `verify_adapters.py`, reloads the nine saved LoRAs and repeats one six-hop evaluation batch
- `audit.py`, rebuilds `summary.json` from the folder or the results archive with the standard library
- `figures.py`, draws the two heatmaps from `summary.json`
- `pack.py`, packs `raw/`, the sources and figures into `finetune-keeps-dial-results.zip`
- `summary.json`, accuracy by model, seed, hop and pass, with the paired contrasts
- `finetune-keeps-dial-results.zip`, prompts, per-example predictions, training logs and a SHA-256 manifest

## Run

```sh
replay=$(mktemp -d)
python audit.py finetune-keeps-dial-results.zip "$replay/summary.json"
cmp summary.json "$replay/summary.json"
python figures.py summary.json .
```

To rerun on a Mac, start from a fresh copy of the folder and the checkpoints in the local Hugging Face cache, then run `python data.py`, `python -u run.py`, `python verify_adapters.py`, `python audit.py . summary.json`, `python figures.py summary.json .` and `python pack.py`. `run.py` records the preregistration's Git commit. `verify_adapters.py` needs the `adapters/` folder, which is not included.

`data.py` reads `models.json` in this folder. If that file is missing, it falls back to `../mac-setup/models.json`, which here lives at `methods/mac-setup/`.

Not included: the nine LoRA adapters in `adapters/` (13 to 15 MB each, LoRA weights).
