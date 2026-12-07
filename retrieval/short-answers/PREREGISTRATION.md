# Highlighter answers · W3 / #02

Frozen before the Kaggle run. Wave 1 scored the token after an equals sign. On 30 of 34 missed arithmetic questions Ouro-1.4B produced a space there. On lookup it scored 36/48 at loop two and 26/48 at loop four. The earlier run did not record the following digit. We will generate a fresh answer at every depth to see whether those misses and losses persist. Short numeric tasks make every answer checkable and let us compare the same question at every exit. A maze would not resolve the scoring error in the existing language experiment.

## Items and checkpoints

Use the immutable test rows in the adjacent Wave 1 corpus for arithmetic and one- or two-hop lookup. Remove only the final gold digit. Add two independently checkable tasks with the same output alphabet. Count occurrences of a named color among eight entries, or identify the digit at a specified rank among five distinct digits. Each seed (101, 202, 303, 404) supplies 12 questions per task. Each count from zero through five occurs twice per panel. Each rank occurs at least twice. All conditions share these 192 strings. Freeze corpus SHA-256 `2e43b888e573feb1f0815d20dbe3bf2ecedd53a592b2e8b4bd5b172de1b627d0`. Rebuild it and independently parse the golds using the adjacent corpus builder.

Use these four releases from highlighter-scale. Pin weights, tokenizer and remote model code together.

| Model | HF repository | Revision | Depth |
|---|---|---|---|
| Ouro-1.4B | ByteDance/Ouro-1.4B | 574fa66cb8bf5abdc979642d01cf2b79b16bfab1 | loops 1, 2, 3, 4 |
| Ouro-2.6B | ByteDance/Ouro-2.6B | 1ed04250da1a9936042725d302e81c8fa2ab5abd | loops 1, 2, 3, 4 |
| Recurrent Llama | smcleish/Recurrent-Llama-3.2-train-recurrence-4 | c466903f9ab35d827438d6a3fffcca95c47a5c1e | loops 1, 2, 3, 4 |
| Regular Llama | smcleish/Llama-3.2-non-recurrent-posttrained | 004e96ace360c1a37c08f4555227136e845087b3 | layers 4, 8, 12, 16 and supplemental layer 14 |

The four main columns match fractions of the loop schedule and fractions of the regular stack. Prelude and coda make the recurrent Llama budgets 14, 20, 26 and 32 blocks. For the equal-block comparison contrast recurrent loop one with regular layer 14, outside the main four-stage trajectory. Apply the regular checkpoint's final normalization and vocabulary head to its truncated stack for every generated token. A sibling shares its starting model, but its native output head trained at full depth. The readout and training objective remain confounds. Generality across unrelated checkpoint families is secondary. Huginn's 32-step schedule and Qwen's lack of a shared parent with Ouro make them less suitable than the Llama pair for this particular contrast.

## Measurement and verification

One private Kaggle notebook, Internet on, two T4 workers, FP16 weights and forward passes. Each question starts with just its prompt, no gold suffix or BOS, using the release tokenizer. For each exit, greedily generate up to six tokens over the entire vocabulary, stopping at tokenizer EOS. Use that same exit for every token in the continuation. Retain prompt IDs, generated IDs, decoded text, first-token string and ID, and first-token total variation distance from the final-depth distribution. The recurrent Llama's initial random state uses a common table of 256 positions per seed, shared across depths, prefixes and decode steps. Never fit checkpoints. The row count is 3,264, including 192 observations of dense layer 14.

On the first question per seed, compare all final-position vocabulary logits at every tested depth with a separately computed FP16 reference. Project the full backbone's matching hidden state for Ouro and regular Llama, and replay the native prelude, core and coda for recurrent Llama. Require top-1 agreement, absolute tolerance 0.002 plus relative tolerance 0.001, and the expected decoder-block count. Fail on nonfinite logits, incorrect pairing, bad digests, or missing rows. A failed check or job may be repaired and rerun in the same notebook with the scoring and outcomes fixed. Record the change.

## Scores and transitions

Primary outcome is the complete leading unsigned integer field after optional whitespace, compared to the known single digit. Read a run of ASCII digits. EOS, whitespace or ordinary sentence punctuation can end a field. Reject signed or embedded answers, unsupported delimiters, decimal and comma-separated numbers when another digit follows the mark, or an unresolved field at the six-token limit. Keep every digit of a wrong multi-digit response. For example, a continuation beginning with a space followed by 7 and a newline earns credit for 7, while 17, 7.5 or prose before 7 do not. Pool unparseable continuations in one category, record the raw text and report their frequency. This operational score concerns the first answer field.

Compare to the legacy score (first token exactly equals the requested digit). Count how often the initial space is followed by a correct field, including Ouro-1.4B on the original arithmetic questions. Directly compare Ouro-1.4B loop two with four on the original lookup questions, including offsetting item changes. At each adjacent primary stage, count wrong-to-right fixes and right-to-wrong breaks, conditioning the rate on all items. Mark every transition and preserve repeated reversals. Report counts and accuracy by checkpoint, task, seed and depth.

Answer settle depth is the earliest stage whose parsed answer agrees with the final parsed answer at every remaining stage. All unparseable responses share one category. Separately reproduce Wave 1 prompt-token settling, requiring the final top token and TV at most 0.15 through the endpoint. Use the four primary exits for these measures. Both definitions use hindsight. For each checkpoint, evaluate predicting final correctness on a held-out seed, holding out each seed in turn. Compare a task-only probability (correct + 1)/(items + 2) to a task-by-settle-stage probability with four pseudo-observations at that task baseline. Report mean squared probability error (Brier score) and its reduction from adding settle depth. Positive improvement favors settle depth. A benefit within this sample would not yield an online stopping rule.

## Intervals and figures

Use 2,000 paired bootstrap draws resampling items within task and seed, with replacement and seed 3721. Keep the entire trajectory and all checkpoints together. For held-out prediction, refit with each resample. Report 2.5th and 97.5th percentiles and per-seed values with intervals. Values describe item variation in the fixed panels for these releases. Unavailable group estimates remain undefined.

The main figure shows the first item in seed 101 for each task with its gold, the answer at every primary stage, and marks for fixes and breaks, side by side across checkpoints. Include all questions in a companion atlas and show aggregate scores so outcomes on the four examples cannot determine the conclusion. Report a null or reversed comparison. A difference between the siblings can establish a difference in their released readouts. These checkpoints and depths do not independently test extrapolation beyond four loops. Discuss Wave 1 separately, including its local exceptions to the broad training-range claim.
