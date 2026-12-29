# MoEUT routes

When does a MoEUT token settle on its experts, does the model need fresh expert choices on later visits, and how far does a small change in one hidden state spread through later routes?

The code runs the released MoEUT C4 checkpoints on two Kaggle T4s: 44M as a development gate, then 244M and 1.04B. `route_hooks.py` records every router's expert IDs, scores and gate weights at each visit to the shared layers. `measure.py` compares each visit's expert set with the final one and uses fitted tuned lenses to find the visit where the next-token prediction settles. It also nudges one input token's state after the first layer and tracks later route and answer changes. `freeze_tasks.py` freezes each token's experts from visit v onward and scores copying and key lookup.

The checkpoints, training code, standalone release, C4 shard and tokenizer are pinned by commit and SHA-256 in `spec.py`. The gate requires each checkpoint's C4 validation loss to be within 0.025 nats per token of the published perplexity.

The design and predictions were written in PREREGISTRATION.md before measurement. Its session names and references to earlier result write-ups point into the original working tree and do not resolve here.

## Files

- `spec.py`, release pins, seeds and tolerances
- `moeut_loader.py`, `restore()` loads a checkpoint through the authors' training code
- `route_hooks.py`, `Trace`, scoped route observation and interventions for one forward
- `corpus.py`, `prompts.jsonl`, `data-sha256.json`, the validation stream and the 100 fixed prompts
- `measure.py`, `freeze_tasks.py`, the GPU measurements
- `worker.py`, one checkpoint and one phase (`gate`, `main` or `freeze`) on one T4
- `launch.py`, `recovery.py`, `bootstrap.py`, run order, the resumed freeze sweep and the pinned PyTorch 2.3.1 and Triton 2.3.1 install
- `build.py`, `moeut-routes.ipynb`, `kernel-metadata.json`, the private Kaggle notebook and its builder
- `audit.py`, recomputes `summary.json` from the results archive on CPU
- `figures.py`, draws per-checkpoint panels, called by `launch.py` at the end of a run
- `moeut-routes-results.zip.sha256`, the checksum of the full results archive

In the sources, K1 is this experiment, R1 the route measurements, R2 the freeze sweep and R4 the nudge. K3 and M9 are other experiments that are not in this repo. The registered main contrast of R2 could not be measured, because the two-hop and carry tasks failed the 60% accuracy gate on 1.04B and no task passed it on 244M. The freeze sweep therefore covers copying and lookup on 1.04B only.

The first Kaggle run stopped during the 1.04B freeze sweep when FP16 logits became nonfinite. `recovery.py` verifies that run's archive and reruns the freeze sweep. The combined archive keeps both runs.

## Run

```sh
python build.py
kaggle kernels push -p . --accelerator NvidiaTeslaT4
shasum -a 256 -c moeut-routes-results.zip.sha256
python audit.py moeut-routes-results.zip --out replay
unzip -p moeut-routes-results.zip summary.json | cmp - replay/summary.json
```

The notebook needs GPU T4 ×2 and Internet, and writes `/kaggle/working/moeut-routes-results.zip`. `audit.py` needs NumPy, SciPy and scikit-learn and no GPU. The code reads no other folder.

Not included: `moeut-routes-results.zip` (703,148,545 bytes) stays out because of its size. Only its checksum is here. It identifies the original archive, and a new run gives a different one, so skip the `shasum` line for a new archive. To push the notebook, first change `id` in `kernel-metadata.json` to your own account.

`prompts.jsonl` and the notebook contain 100 short web-text excerpts from AllenAI's C4 at the revision pinned in `spec.py`. The MIT License of this repository does not cover them.
