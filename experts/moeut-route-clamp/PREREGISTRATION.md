# Routing rules for MoEUT past its trained depth (E1)

Frozen 5 December 2026, before model execution.

## Question

MoEUT 244M and 1.04B were trained with 9 passes through their shared layers. Past 9 passes, held-out loss rises and the expert choices keep drifting to sets the model did not see in training ([moeut-depth](../moeut-depth/PREREGISTRATION.md)). Does holding the extra passes to expert choices from the trained passes slow the loss increase?

## Models and gate

The released C4-244M and C4-1040M checkpoints, the pinned training checkout, tokenizer, FP16 autocast and Triton kernels from [moeut-routes](../moeut-routes/spec.py), one model per Kaggle T4. Before any extension, every native and route-hooked forward on K1's 25 prompt batches must match the archived FP16 logit hashes in [k1-logit-hashes.json](k1-logit-hashes.json) byte for byte.

## Routing rules

A pass is one run through all physical layers. Passes 1 to 9 run natively under every rule. For pass p > 9, each physical layer, site (MLP, attention V, attention O) and token takes its expert IDs from a source pass. Gate weights are recomputed from the current scores for those IDs.

- **free:** the native router (no change).
- **hold9:** the source is pass 9.
- **cycle5-9:** passes 5, 6, 7, 8, 9, 5, 6, … in order.
- **replay1-9:** passes 1 to 9 in order, then again.
- **random:** a pass drawn uniformly from 1 to 9 for each extra pass, the same draw for every layer, site and token (seed 1729). Control for "any trained routing".

## Measurements

The first 128 windows of K1's validation stream (1,024 targets each, 131,072 targets), two windows per batch. One forward per batch and rule to pass 36, reading the native head after every pass. Per window and pass: summed NLL, count of nonfinite targets and top-1 next-token hits.

Checks: under free, the pass-9 readout of the first batch equals a native 9-pass forward byte for byte. For every rule, NLL sums at passes 1 to 9 equal those of free.

## Predictions

If drifting expert choices cause part of the failure, hold9, cycle5-9 and replay1-9 have lower mean loss than free at passes 18 and 36, and random is closer to free. If the rules match free within 0.05 nats at pass 18, the extra-depth failure comes from the state, not from the routing. Report per-rule loss at passes 9, 13, 18, 27 and 36 with 95% window-bootstrap intervals for the difference from free (2,000 resamples, seed 1729), and the share of nonfinite targets.

## Figure

Mean loss against pass count, one line per rule, one panel per checkpoint, with pass 9 marked.
