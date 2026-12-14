# Kaggle parity extra

Do a Mac mini on Apple MPS and two Kaggle T4s produce the same greedy tokens for Huginn, Nanbeige, Parcae and Dory at their native depth?

`worker.py` runs one checkpoint in FP32 with no KV cache, greedy decoding and up to eight new tokens, on either backend (`mac` or `kaggle`). Huginn and Parcae draw a random initial state, so the Mac exports its FP32 state bank and the Kaggle worker replays the same bytes. Each forward checks the SHA-256 of the state it uses. The 257 prompt occurrences are 145 for Huginn, 106 for Nanbeige and 3 each for Parcae and Dory. `audit.py` compares the token IDs and the full first-step vocabulary logits. In `summary.json` all four models pass with 257 of 257 matching sequences, and the largest first-token logit gap is 0.00013 (Nanbeige). This backs the post's statement that results from the Mac and the T4s can be combined. `agreement.png` shows the paired agreement per model next to the Mac's checks against archived outputs.

The four Hugging Face revisions and their Transformers versions are pinned in `models.json`. PyTorch is 2.11.0 on both backends.

The design and predictions were written in PREREGISTRATION.md before measurement. Its session names and references to earlier result write-ups point into the original working tree and do not resolve here.

## Files

- `prepare.py`, freezes the prompts, input IDs and archived observations into `prompts.json`, `archive-references.json`, `constraints.json`, `packages.json`, `models.json`, `m0-local-smoke.json` and `sources.json` (hashes of the inputs it read)
- `worker.py`, native inference on one backend with initial-state replay
- `run_mac.py`, runs the Mac worker for each model in its own environment, one at a time
- `build.py`, writes `kaggle-parity-extra.ipynb` and the state-bank file for the private Kaggle dataset
- `launch.py`, `kernel-metadata.json`, the Kaggle side: four isolated installs, one worker per model
- `import_device.py`, imports a downloaded Kaggle output and checks its sources against a Git commit
- `audit.py`, rebuilds `summary.json` and `parity.json` from the results archive
- `figure.py`, draws `agreement.png` from `summary.json`
- `pack.py`, builds the results archive
- `checksums.sha256`, `kaggle-parity-extra-results.zip.part04`, the results archive checksums and its last part

## Run

```sh
python3 prepare.py
~/.venvs/loop-mac/bin/python -Bu run_mac.py
python3 build.py
kaggle kernels push -p . --accelerator NvidiaTeslaT4
cat kaggle-parity-extra-results.zip.part* > kaggle-parity-extra-results.zip
shasum -a 256 -c checksums.sha256
~/.venvs/loop-mac/bin/python -B audit.py kaggle-parity-extra-results.zip --out replay
~/.venvs/loop-mac/bin/python -B figure.py
```

`run_mac.py` uses the three Python environments set up in [mac-setup](../mac-setup). The Kaggle notebook needs GPU T4 ×2, Internet and a private dataset holding `states/k6-initial-states.bin`, which `build.py` writes from the extracted state banks.

`prepare.py` reads sibling folders by their old relative paths. `../mac-setup` still resolves to [methods/mac-setup](../mac-setup). `../question-swap` and `../growth-and-break` now live at [trained-range/question-swap](../../trained-range/question-swap) and [trained-range/growth-and-break](../../trained-range/growth-and-break). It also needs `mac-setup-results.zip` and `parity.json` in mac-setup, and `question-swap-results.zip` and `growth-and-break-results.zip` in the other two. All three archives are in this repo. `import_device.py` reads sources with `git show` at `experiments/loop-transformer/kaggle-parity-extra/` in the original repository, so it does not run here.

Not included: `kaggle-parity-extra-results.zip.part01` to `part03` (about 63 MB each) stay out because of their size. Without them the archive cannot be assembled, so the audit commands need a fresh run.
