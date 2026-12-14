# Edit thought vs memory

Does a looped model hold an edited fact for fewer loops when the edit is to its hidden state than when it is to a weight?

The plan compared two edits on the same facts. A state edit swaps the subject's hidden state for a donor's, and a weight edit adds a rank-one ROME change to one MLP down projection. The study stopped at its first gate. On 140 eligible facts the regular Llama's ROME edit gave the target answer every time, but its accuracy on neighboring subjects fell by 11.9 points, past the 10-point limit. No looped model was edited. The state-edit arms moved to [state-edit-duration](../state-edit-duration), which reuses this folder's frozen fact panels and reports the numbers in the fourth bullet of the post's "Results that did not hold up". This folder supplies those panels and the stopped weight-edit gate.

`generate.py` builds the panels from hand-written capital, language, continent and headquarters facts, with a France to Japan pair fixed for the capital example. Each fact has a donor, two paraphrases, five neighbors and a two-hop prompt. `panels/` holds the tokenizer-specific panels for Recurrent Llama 4, Huginn and Ouro. The checkpoints are pinned in `models.json`. The ROME covariance comes from 50,000 tokens of WikiText-103 at revision `b08601e0`.

The design and predictions were written in [PREREGISTRATION.md](PREREGISTRATION.md) before measurement. Its session names and references to earlier result write-ups point into the original working tree and do not resolve here.

## Files

- `generate.py`, the `*.tsv` sources, builds `facts.jsonl`, `donors.jsonl`, `paraphrases.jsonl`, `neighbors.jsonl` and `ripples.jsonl`, with hashes in `inputs.sha256`
- `panels/{llama4,huginn,ouro}/`, the same panels for the other tokenizers
- `model.py`, the replay, adapted from [question-swap](../../trained-range/question-swap)'s `adapter.py`
- `gate.py`, parity, no-op and eligibility gates
- `trace.py`, `tracing_summary.py`, causal tracing to choose the edited layer
- `corpus.py`, freezes the WikiText tokens for the covariance
- `rome.py`, the gated ROME adaptation, with the original license in `ROME-LICENSE`
- `bridge_check.py`, `bridge-alternates.*`, extra clues for two-hop prompts that named their own bridge subject
- `audit.py`, rebuilds `summary.json` from `raw/` and replays one saved edit
- `figures.py`, draws `tracing.png` and `validation.png`; `bundle.py` packs the results archive
- `raw/`, gate, trace and validation records, with the 140 saved rank-one edits in `raw/deltas/` and hashes in `raw.sha256`
- `edit-thought-vs-memory-results.zip`, the same evidence packed, with its SHA-256 alongside

## Run

```sh
shasum -a 256 -c edit-thought-vs-memory-results.zip.sha256
shasum -a 256 -c raw.sha256
python audit.py                 # --offline-only skips the model replay
python figures.py
```

A fresh measurement runs `gate.py`, `corpus.py`, `trace.py` and `rome.py` in that order, then `bridge_check.py --measure`, `audit.py --write`, `figures.py` and `bundle.py`. Use a copy of this folder with an empty `raw/`. These steps expect an Apple Silicon Mac, the pinned checkpoints and the WikiText Parquet shards in the local Hugging Face cache. The scripts read only files in this folder.
