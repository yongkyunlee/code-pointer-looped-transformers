# Mac setup

Does a Mac mini on Apple MPS reproduce the greedy tokens of earlier Kaggle T4 runs closely enough to use it for the later experiments, and in which precision?

The Mac is an Apple M6 Mac mini with 32 GiB. `parity_worker.py` replays three archived Kaggle runs on MPS for Ouro, Qwen, the four-loop Recurrent Llama and its regular sibling: the Ouro and Qwen depth sweep, the sibling completions, and a native four-loop digit test. Each archived cell needs at least 95% exact greedy sequences. A model starts in FP16 and moves to FP32 or BF16 only if FP16 misses any cell. `summary.json` records the passed gate and the selected precisions: FP16 for Ouro, Qwen and the regular Llama, FP32 for Recurrent Llama. `ATTENTION_CONTROL.md` explains why plain FP16 attention failed on Recurrent Llama on MPS. Parcae, Dory and Nanbeige have no archived Kaggle runs, so `check_native.py` only checks them at native depth in FP16 and FP32. [kaggle-parity-extra](../kaggle-parity-extra) later checks those three and Huginn against T4s. This folder backs the post's statement that runs on released models checked native-depth outputs against archived results before any intervention.

The eleven checkpoints and the Parcae tokenizer are pinned by revision in `models.json`.

The design and predictions were written in PREREGISTRATION.md before measurement. Its session names and references to earlier result write-ups point into the original working tree and do not resolve here. `ATTENTION_CONTROL.md` and `NANBEIGE_CHAT.md` are addenda written before the runs they describe.

## Files

- `models.json`, revisions, native depths and the Python environment for each checkpoint
- `download.py`, fetches the pinned files and checks weight SHA-256
- `reference.py`, opens the archived Kaggle ZIPs and checks their SHA-256
- `grid_adapter.py`, `sibling_adapter.py`, `decoding.py`, model adapters and decode loops copied from the archived Kaggle source
- `attention.py`, `attention_check.py`, FP32 attention on MPS and the CPU comparison behind it
- `parity_worker.py`, `run_parity.py`, the MPS replay, one model and precision per process
- `native.py`, `check_native.py`, `run_native.py`, native smoke, chat and capacity checks
- `swap_probe.py`, load-only checks for swap traffic
- `audit.py`, rebuilds `parity.json` and `summary.json`
- `figure.py`, draws `parity.png` from `parity.json`
- `publish_ready.py`, writes the ready marker the later experiments wait for
- `mac-setup-results.zip`, raw outputs, package freezes and logs

## Run

The three environments `loop-mac`, `loop-mac-nanbeige` and `loop-mac-dory` use Python 3.12.16 and PyTorch 2.11.0, with Transformers 4.55.0, 4.45.1 and 5.24.1. The package freezes are in `mac-setup-results.zip` under `raw/packages-*.txt`.

```sh
mkdir -p raw
unzip -jo mac-setup-results.zip 'raw/packages-*.txt' -d raw
uv venv --python 3.12.16 ~/.venvs/loop-mac
uv pip install --python ~/.venvs/loop-mac/bin/python -r raw/packages-loop-mac.txt
HF_HUB_DISABLE_PROGRESS_BARS=1 ~/.venvs/loop-mac/bin/python -u download.py
~/.venvs/loop-mac/bin/python attention_check.py
~/.venvs/loop-mac/bin/python -u run_parity.py
~/.venvs/loop-mac/bin/python -u run_native.py smoke
~/.venvs/loop-mac/bin/python -u run_native.py chat nanbeige
~/.venvs/loop-mac/bin/python audit.py --zip mac-setup-results.zip --out replay
~/.venvs/loop-mac/bin/python figure.py
```

Repeat the two `uv` lines for `loop-mac-nanbeige` and `loop-mac-dory`.

`reference.py` reads three archives by their old relative paths: `../ouro-depth-sweep/ouro-depth-sweep-results.zip`, `../sibling-completions/sibling-completions-results.zip` and `../trained-depth-sweep/trained-depth-sweep-results.zip`. The three folders now live at [trained-range/ouro-depth-sweep](../../trained-range/ouro-depth-sweep), [trained-range/sibling-completions](../../trained-range/sibling-completions) and [trained-range/trained-depth-sweep](../../trained-range/trained-depth-sweep). The last two include their results archives. The ouro-depth-sweep results ZIP is not in this repo because of its size, so `run_parity.py` and `audit.py` cannot run. `download.py`, `attention_check.py` and the native checks do not need them. `publish_ready.py` reads Git history of the original repository.
