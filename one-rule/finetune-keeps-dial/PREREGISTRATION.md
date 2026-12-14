# M6 · Fine-tuning and test-time recurrence

Frozen before GPU measurements. Card G4 asks whether increasing depth after a short-chain fine-tune improves six-hop answers on unseen symbols. The primary contrast is the change in unrestricted next-token accuracy from four to eight passes on six-hop test rows for Recurrent Llama 4. Pair the same test rows and training seeds at both depths. Report all three seed differences, their arithmetic mean in percentage points, the corresponding regular-sibling contrast and the paired difference between models.

## Models and depth

Use M0's local snapshots and Python environment on the Apple M6, in FP32 with math SDPA, one checkpoint at a time. Reserve the GPU alone because the recurrent training process may exceed 10 GB. The layer schedule and seeded initializer follow M0's sibling adapter at `2d3af489b4a53b5ebb9aca6e0a3da315a8332e1a`. Disable the KV cache.

| Checkpoint | Hugging Face revision | Fine-tuning depth |
|---|---|---:|
| smcleish/Recurrent-Llama-3.2-train-recurrence-4 | c466903f9ab35d827438d6a3fffcca95c47a5c1e | 4 |
| smcleish/Llama-3.2-non-recurrent-posttrained | 004e96ace360c1a37c08f4555227136e845087b3 | 1 |
| smcleish/Recurrent-Llama-3.2-train-recurrence-32 | a5f6f126e9d9302445346844f1d7d29d111a06eb | 4 |

The secondary checkpoint repeats the full fine-tuning protocol at four passes. Its pretrained mean is 32. Evaluate zero-shot and trained checkpoints at 1, 2, 4, 8, 16 and 32 passes. Regular Llama executes physical layers 0–5 once, 6–11 the requested number of times and 12–15 once. Recurrent Llama executes its four prelude layers, its shared six-layer core at every pass and its four coda layers before vocabulary projection.

## Data and scoring

Use a shuffled table with twelve edges forming one random directed cycle. Choose a uniform start. Every symbol occurs exactly once as a key and once as a value. Neither a terminal node nor the number of edges reveals the answer. A table has the same format at every hop. Render space-separated letters and arrows, followed by a period and “Start at X, take N steps. Answer:” (singular at one). The answer is a space and one letter. Provide the prompt alone, score the top token across the full vocabulary and use only the answer loss in training. Check the full prompt-plus-answer tokenization, including the prompt boundary, under all three pinned tokenizers. Include the native start-of-text token. Hash all prompt files.

Use upper- and lowercase A–M for training and N–Z for testing. The pilot uses separate tables and training symbols. Freeze 1,024 unique training examples from data seed 61001, with 256 each at hops 1–4. Use training seeds 61011, 61012 and 61013. Within each optimizer batch shuffle two examples per hop and shuffle rows within hop without replacement per seed. All models get identical rows and order within a seed. Freeze a single independent test panel from seed 61002 with 64 new tables per hop from 1–8, except 128 at six hops (576 total). Seed the recurrent initial state per example from its split and ID, independent of model, batch, training seed and depth. Use the same draw across all exits. Use pilot data seed 61003. No model outputs determine data selection.

## Fine-tuning

Train rank-16 LoRA with alpha 32 and zero dropout on each attention output projection and MLP down projection throughout the network. Initialize A with Kaiming uniform and B with zeros. Freeze all base parameters including embeddings and the language-model head. Match optimizer steps (128), effective batch (8), constant AdamW learning rate (0.0003), betas (0.9, 0.999), epsilon (1e-8), weight decay (0), and gradient-norm clipping (1). Start each seed from the released weights and fresh adapters. Use four-row microbatches, accumulating two equal losses. If a resource limit requires smaller microbatches use a common divisor of eight for all arms and record it before the main runs. The recurrent training graph includes all four core visits with no detach. Evaluate only the final update. Collect every zero-shot grid before the first main training update.

## Gate and measurements

On separate pilot tables, check a manual exit against an independent native call with the same state at native depth and at four passes (regular native call uses a physically repeated layer list for four passes). Require equal greedy token IDs, finite logits and a maximum absolute logit error divided by the maximum absolute native logit below 0.001. Confirm zero-initialized adapters reproduce the manual logits. On a pilot backward pass, require finite positive gradient norms at the output of every visit of the last shared core layer, including the first. For regular Llama check the middle group's output at native depth. Require finite nonzero adapter gradient, frozen base parameters, and a finite update that changes logits. Discard the pilot update and reload. Stop and archive evidence if a scientific gate fails. A launcher, device-access or resource error may be repaired and retried before classifying a scientific gate.

Collect per-row predictions, gold token IDs and counts, training loss and preclip gradient norm, batch IDs, synchronized time per optimizer step, process peak RSS, and sampled Metal driver allocation. Report training median and mean step time and peak memory by run. Record hardware, software versions, seeds, prompt digests, preregistration commit and elapsed time. Plot the two primary post-training grids on one common 0–100% color scale, averaging the three seeds at each cell. Include the secondary grid and all zero-shot values in the audited summary.

## Interpretation

A mean increase of at least five percentage points with a positive change in all three seeds supports a six-hop benefit from doubling the recurrent fine-tuning depth at inference. A mean at or below zero with all seed changes nonpositive counts against the predicted gain. Other outcomes are inconclusive. Use “solves six-hop chains” only for at least 50% mean accuracy and distinguish this from a depth gain. Report whether the regular sibling declines and whether a depth greater than four exceeds four at six hops. If the trained recurrent sibling fails to exceed its own zero-shot score on mean one-to-four-hop held-out accuracy at depth four, qualify any inference about transfer of a learned skill. Identical test prompts across seeds do not provide three independent test panels. The checkpoint pair differs in architecture and pretraining history.
