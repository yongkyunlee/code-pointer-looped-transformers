# Choosing an exit on a checkable language task

Frozen before model execution. Plan W5 and maze mechanism M6. Can a rule that sees only the computation so far return a correct digit closer to the accuracy of an answer-aware oracle than running to the model's reference depth? What decoder work does the rule require?

## Questions and checkpoints

Use addition and lookup because the answer is known exactly and each prompt needs only one decision. Wave 1 often scored an arithmetic answer wrong because a space preceded the digit. Score the highest logit among the ten digit continuations, after a fixed newline and the literal prompt suffix `Answer:`. Also save the unrestricted top token. Conditional accuracy measures choosing a digit when the format is given. It does not measure free generation. This design tests released language models directly and avoids training another maze checkpoint.

The corpus SHA-256 is `d41f6a7106700ca2c215dcadb6035be1203cc7b596d8950ebba4bedaddcbb1bf`. Ask for the units digit of a two-digit addition or retrieve a digit from five shuffled key/value pairs. Seeds 113, 227, 349 and 461 each supply 10 calibration and 30 test prompts per task. Balance the ten answer digits within every seed, task and split. Use identical prompts across all checkpoints and exits. A seed identifies a disjoint panel and controls inference randomness. These are single released weight sets. Never use test answers for tuning.

| Release | Revision for weights, tokenizer and custom code | Exit grid |
|---|---|---|
| ByteDance/Ouro-1.4B | 574fa66cb8bf5abdc979642d01cf2b79b16bfab1 | Every loop 1–4 |
| tomg-group-umd/huginn-0125 | bb6621b65e90b6a4b9b29ef88dc83866d450470c | Loops 1, 2, 4, 8, 16, 24, 32 |
| smcleish/Recurrent-Llama-3.2-train-recurrence-4 | c466903f9ab35d827438d6a3fffcca95c47a5c1e | Every loop 1–4 |
| smcleish/Recurrent-Llama-3.2-train-recurrence-8 | 45f95e3b88202225e9f948db4441a188b38e7d15 | Every loop 1–8 |
| smcleish/Llama-3.2-non-recurrent-posttrained | 004e96ace360c1a37c08f4555227136e845087b3 | Layers 4, 8, 12, 16 |

Use the deepest listed exit as the reference. Huginn sampled depth during training. Its mean of 32 is not its maximum. Scoring intermediate recurrent outputs uses the release's output head and coda where present. For intermediate regular layers, apply the final norm and output projection to the layer output. The primary figure compares the regular Llama and the four-loop Llama from the same family. Different post-training and the regular model's untrained intermediate readout limit causal claims about weight sharing.

## Policies and work

At each eligible exit compute the following decisions on the last prompt token. Choose the lowest numbered digit in a tie. Fall back to the reference when a condition has not fired. No rule gets a future state or an answer label at test time except the oracle.

- **Reference** uses the full trained or reference depth for every prompt.
- **Oracle** chooses the first correct exit, or the first exit if all are wrong. Its accuracy bounds this exit grid. It knows the answer and is charged only the path it chooses. Its cost is an optimistic lower bound.
- **Constant** uses one fixed exit per checkpoint chosen on calibration. This measures whether a decision per prompt adds anything over a shorter fixed run.
- **Confidence** exits when the largest probability under the ten-digit softmax meets the calibrated threshold. Candidate thresholds are 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95 and 0.99.
- **Agreement** exits at the second consecutive eligible exit with the same winning digit.
- **State change** follows the Wave 1 criterion of two consecutive relative changes at or below 5%. Use Euclidean distance at the last token between eligible boundary states divided by the previous state's norm. Huginn's intervals are unequal. The earliest possible stop is the third observation.
- **Ouro gate** exits at the first cumulative exit probability reaching a calibrated threshold. Convert conditional hazards to a cumulative probability and assign remaining mass to the fourth exit. Sweep 0.01, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.70, 0.80, 0.90, 0.95.

For confidence, gate and constant, optimize calibration accuracy minus 0.10 times the ratio of mean decoder-block calls to the reference calls, separately for each policy and checkpoint. Break utility ties by lower mean cost, then grid order as printed. Pool tasks and seeds for calibration. Freeze the settings for all test summaries.

Count decoder blocks executed over the prompt per input token under a single-prompt implementation that retains the recurrent boundary. Ouro uses 24 per loop and regular Llama uses one per layer. For each Llama retrofit count four prelude blocks, six per loop, and four per coda evaluation. For Huginn count two prelude, four per loop and two per coda evaluation. Confidence and agreement require the coda at every inspected exit. State change only needs the coda at the chosen exit. A fixed budget and the oracle also pay for one coda. Audit the architecture against the checkpoint. The offline sweep measures decisions and reconstructs these block counts. They omit head projections, gates, normalization, transfers and batch effects. They do not measure latency or equalize the cost of different block widths.

## Estimates and execution

Report accuracy, mean charged blocks, and the accuracy difference versus the reference, calibrated constant and oracle, with per-seed estimates. Show fixed-exit accuracy by task as a control. For the descriptive closest practical rule, choose the smallest held-out oracle accuracy gap, then cheapest mean cost, then confidence, agreement, state change, gate in that order. Report all policies regardless of rank. Comparisons following test-set ranking are descriptive. Bootstrap complete prompts within each test seed and task, 2,000 draws with NumPy seed 3721. Use identical draws for models and rules, including paired differences. Give central 95% percentile intervals conditional on the weights, seed panels and calibration choices.

Run one private Kaggle notebook with two Tesla T4 GPUs and Internet enabled. Use FP16, cache disabled, eval mode and pinned Transformers 4.55.0. Check parity against native forward logits on validation prompts at intermediate and reference depths where a native exit exists. At regular intermediate exits verify the final-norm lens separately. Require finite logits, matching top token and numerical agreement (rtol 0.001, atol 0.002). Preserve checks in the archive. Abort on failures, record any implementation correction, and repeat the same protocol in the same notebook. Keep weights off the local machine.

We expect answer-aware selection to improve accuracy when correct intermediate digits are later lost. A deployable rule may spend more blocks than the reference if it repeatedly runs a coda. A flat curve, an early exit on a wrong answer, or a calibrated constant matching every adaptive rule all bear on whether stopping helps. This grid tests where to stop by reference depth. Wave 1 supplies the separate evidence on running past the training regime, including the modest fifth-loop improvement after four-loop maze training.
