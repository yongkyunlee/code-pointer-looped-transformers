# M1 · Question swap and state wipe

Frozen before any checkpoint forward for M1. We ask how long the old prompt affects the answer after changing the input to a loop, and how often a model recovers the answer after replacing its carried state. [Source trace completed before registration](MODEL_PATHS.md) · [Weight and tokenizer pins](models.json)

## Checkpoints and machine

Use the Apple M6 Mac GPU alone, loading one checkpoint per process, offline, in M0’s `~/.venvs/loop-mac`. Use math SDPA where applicable, eager attention for Ouro, FP32 for the recurrent Llama siblings, FP16 for Huginn, Ouro and regular Llama, FP16 weights with FP32 attention for Parcae. Use eval mode and no KV cache. Regular Llama has 16 native layers. The four re-read checkpoints have 32 (Huginn), 4 and 32 (Llama), and 8 (Parcae) native loops. Ouro has four. Save software, hardware, revisions, wall clock and sampled Metal driver allocation plus process peak RSS.

## Frozen data and random states

Use raw text without BOS, chat template, padding in scored positions, or generated tokens. The target is exactly one additional token when appended to the prompt. Correctness requires that token to rank first over the full vocabulary. Paired prompts have equal lengths and differ by exactly one token under every listed tokenizer. Within each family the 50 pairs have disjoint prompt texts. Every same-answer control has matching token length and a different prompt. The deterministic builder uses tokenizer checks alone. The side designated old fixes the direction. P2’s bank contains 2,057 distinct prompts from the four families, ordered by a hash of their text. The P1 and P2 panels can share texts.

| Manifest | Count | SHA-256 |
|---|---:|---|
| pairs.jsonl | 200 pairs | `b322c50d5efa8ff8bd873721fd92970a7273298e56519b3dac6ced0afb3a5f0b` |
| prompts.jsonl | 2,057 prompts | `5451937b0f91a69db4b19659d4bc9adb0dc7a2b536700a189be7af02d738f71a` |

For Huginn, both recurrent Llamas and Parcae, draw the checkpoint’s own initial state on MPS from a fixed 512-position template, sliced to prompt length. Use the recorded prompt seed (SHA-256 prefix of `M1-state/` plus text, reduced modulo 2³¹−1). For P1 use the old prompt’s seed on all three prompts, including clean target and all swaps. For P2 every recipient and donor uses its own seed. Norm-matched replacements use a deterministic independent Gaussian draw per prompt, model and boundary, shared between the two spatial masks. Keep the original initial state for the reset arm. All repeated evaluations of an item use the same positional state.

## Validation and eligibility gates

Before interventions, compare manual native-depth exits with an independent native forward on “The red box holds a pear. It holds a”. Use a common initial state. Require finite full-vocabulary logits, identical greedy token, and elementwise error at most 0.025 + 0.002 × absolute native logit (FP32 0.001 + 0.0001 × absolute logit). Check intermittent exits leave the continuing state untouched; a self swap and a loop-zero target must reproduce their clean trajectories on a held-out pair using the same execution shape. Repair coding or device problems with the original criteria, logging attempts. If a valid gate fails, stop that affected arm and retain evidence. Independent cards and checkpoints may continue.

P1 retains every pair on which the checkpoint gives both correct native answers. Record the two unrestricted token IDs for all 200. The same-answer control’s correctness is recorded separately and has no effect on the main panel. Report unavailable slopes or contrasts if the data do not define them.

For P2, score the frozen bank before the wipe. Accept correct native or clean 32-loop answers (regular Llama requires a correct final answer at layer 16). Select the first 300 qualifying prompts in manifest order per model with an available donor. Choose an equal-length unrelated donor with a different gold answer from the fixed bank by hash order, preferring another family, excluding the same text. Donors need not themselves qualify. If the bank supplies fewer than 300, stop P2 for that model and report the count. Retain the native correctness flag to identify recipients correct only at the higher reference depth. Archive all tested eligibility outcomes and token IDs.

## P1 · Switching latency

On re-read models, follow the old prompt for r = 2, 4, 8, 16 or 32 complete loops. Preserve the full carried state and switch all positions to the target prelude from loop r+1 through 64. For Parcae switch the core and exit value inputs too. Run identical-prompt and different-prompt/same-answer controls on the same grid. A swap at 0 must match a clean target with the matched initial draw. Record unrestricted top ID on every measured boundary; record full-vocabulary softmax probabilities of Paris and Tokyo for Huginn pair capital-000 at r=8, including the clean prefix. Keep this display pair even if a crossing fails to occur, labeling eligibility. If it fails eligibility, show only the clean eligibility evidence.

Latency is the earliest offset at which the target is first and stays first through loop 64. Include offset 0 if the pre-swap state already reads as the target at r and stays there. The r readout for the primary uses the old readout; separately record the new Parcae coda on the same state at r. If the final top ID differs, label the event unobserved by 64. Never assign those cases an artificial latency. Report counts and denominators by model and r, with median latency among observed switches. Primary slope is OLS on the five cell medians against log₂(r), in loops per doubling. Primary sibling contrast is recurrence 4 minus recurrence 32 on their intersection of eligible pairs, with censoring applied within each cell. Bootstrap whole pairs 10,000 times (NumPy seed 20261125, percentile 95% intervals), keeping sibling outcomes and r values together. Report the number of defined replicates. Show the observed-switch and no-switch counts alongside the slopes because follow-up shortens at later swaps.

A positive sibling contrast and a rising recurrence-4 slope with roughly flat Huginn and recurrence-32 curves support the prediction. Use ±1 loop per doubling as the equivalence band for “flat”; an interval crossing a band edge is inconclusive. Rising slopes in all three with lower bounds above +1 contradict flatness. Parcae is descriptive. Slopes summarize observed switches.

## P2 · Answer recovery

At the boundary after 8 complete loops (secondary 4 and 16), fork the recipient and replace either its last state vector or the full sequence with (1) the donor state after exactly the same number of loops, (2) an isotropic Gaussian vector separately normalized to each recipient position’s current norm, or (3) its original initial state. Preserve positions, native prompt re-reads and clean reference trajectories. For Ouro and regular Llama the initial state contains the token embeddings, making this arm a restart with prompt information. The regular reference uses the same three interventions and two masks after ordinary layer 8, then follows only the remaining eight distinct layers.

Record unrestricted top IDs immediately after replacement and after each of 24 additional loops. The regular model uses its final norm and output head on each layer boundary and ends at layer 16. Report the share of the 300 whose gold clean answer is first at each offset, with clean trajectories alongside. Also report the share that has recovered at least once, and separate recipients correct only at the higher reference depth. Immediate survival counts at offset 0. Primary P2 figure uses the donor condition at 8, showing both masks. Tabulate the norm-matched, initial-state and secondary-depth arms. Recovery after a full donor wipe in re-read models, coupled with better last-only than full donor recovery in Ouro, supports the prediction. Similar full and last-only recovery in Ouro or sustained failure after full wipes in re-read models counts against it. Cross-model differences are descriptive.

The archive will include raw eligibility and trace rows, package and resource receipts, logs and executed source. The audit rebuilds the summary and figures without GPU inference. Gate failures receive the measured gate evidence in place of unmeasured curves.
