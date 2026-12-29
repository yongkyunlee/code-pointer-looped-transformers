# Question swap

The prompt pairs, model adapters and saved results of an earlier state-swap run. [reread-intervention](../reread-intervention/) reads them, and [homing-test](../homing-test/) is the state swap that the post reports.

The run covered six checkpoints: Huginn-0125, Recurrent Llama 4 and 32, Parcae 1.3B, Ouro-1.4B and the regular Llama sibling. One part switched the re-read input to a paired prompt partway through. The other part replaced the carried state after loop 4, 8 or 16 (layer 8 for the regular Llama) for 300 prompts per model that the model answered correctly. Parcae passed its native parity check but then gave non-finite logits in the eligibility screen, so it has no rows for either part.

Checkpoints are pinned by commit in [models.json](models.json). The run used a Mac mini (Apple M6, 32 GiB) on MPS.

The design and predictions were written in [PREREGISTRATION.md](PREREGISTRATION.md) before measurement. Its session names and references to earlier result write-ups point into the original working tree and do not resolve here.

## Files

- `prepare.py`, `pairs.jsonl`, `prompts.jsonl`, the tokenizer-only builder and its 200 pairs and 2,057 prompts
- `adapter.py`, `attention.py`, one loop of each model with its state exposed, and FP32 attention for MPS
- `gates.py`, the native parity checks, the no-op controls and the eligibility screen
- `measure.py`, the input switches and state replacements
- `question-swap-results.zip`, the raw rows, receipts, logs and all sources of the run, with `.sha256` beside it. `run.py` (the entry point that calls `measure.py`), `audit.py` and the `MODEL_PATHS.md` that the preregistration links to are only inside it, under `source/`

```sh
shasum -a 256 -c question-swap-results.zip.sha256
```
