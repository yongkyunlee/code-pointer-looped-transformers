# Repeating different layers in a regular Llama

W4 follow-up. Freeze the layer choices, prompts, depths, comparisons and scoring before inference. W4 repeated the regular Llama's middle six layers. In 00zv that model changed its completion of “The capital of France is” from Paris to Nice at eight passes. In a small regular Transformer, changing the repeated layers from a single interior layer to the final pair raised deep exact-sum accuracy from 4.2% to 80.6%. Those percentages count all test sums. Here we measure accuracy and count which originally correct answers survive. We expect the choice of layers to matter.

## Checkpoints and layer order

Use the two released siblings from the same Llama-3.2-1B parent without updating their weights. The regular model has 16 layers. Execute every layer in its original order, inserting extra complete passes through the selected contiguous slice immediately after its first use. The prefix and suffix each run once. All regular rules recover the native stack at one pass. The table uses one-based inclusive layer numbers.

| Rule | Layers repeated | Reason |
|---|---|---|
| Middle six | 7–12 | Reproduce W4 and 00zv. |
| Last two | 15–16 | Test the final-pair intervention from the controlled study. |
| Last six | 11–16 | Change location while keeping the W4 width. |
| Single middle | 9 | Repeat one of the central layers, inside W4's slice. |
| Middle two | 9–10 | Compare with the last pair at identical width. Layer 9 is shared with the single-middle rule. |
| Recurrent reference | Six trained core layers | Run the native four-layer prelude and four-layer coda around the recurrent core, including its learned input adapter. |

The regular checkpoint is pinned to [004e96a](https://huggingface.co/smcleish/Llama-3.2-non-recurrent-posttrained/tree/004e96ace360c1a37c08f4555227136e845087b3). The recurrent mean-4 checkpoint and its model source are pinned to [c466903](https://huggingface.co/smcleish/Recurrent-Llama-3.2-train-recurrence-4/tree/c466903f9ab35d827438d6a3fffcca95c47a5c1e). Freeze the W4 adapter at repository commit `17e2d9bfe3dbfb8493330cbe9db401e3310270b7`, the 00zv generation procedure at `eda4f1d2a0436d0ac3befe1ad5f149691ab57579`, and prior evidence at `ea7e322b7a710f74710cb104d28bc0b9ffb8a828`. Use the same Transformers 4.55.0 dependency. Record executed sources and SHA-256 hashes in the output.

## Matched cost and literal passes

Evaluate every rule at the union of two grids, on both scoring panels. First use 1, 2, 4, 8, 16, 32, 64 and 128 passes. Then match W4's extra layer calls at 0, 6, 18, 42, 90, 186, 378 and 762. With a slice of width w, p passes add (p−1)w calls. At +762 calls this gives 128 six-layer passes, 382 two-layer passes or 763 single-layer passes. Count calls per forward. The count excludes the output head and does not estimate wall time, FLOPs or the total cost of generating eight tokens. The recurrent reference starts at 14 calls and the regular sibling at 16. Four is the recurrent model's target mean during training. One pass supplies the baseline for within-model comparisons.

## Inputs and measurements

Reuse all 320 W4 digit prompts, with corpus SHA-256 `fa74443d57433f5951b181526adf25b4c28009abe7443a7384c08ea700039725`. Seeds 101, 202, 303 and 404 each supply 20 prompts in each of arithmetic, named lookup, sorting and indexing. Every rule receives identical inputs at every depth. The W4 adapter reproduces the seeded recurrent state across prompt prefixes and depths. Verify that each digit adds a single distinct token to the unchanged prefix. Score the highest-logit digit of the ten, resolving ties in ascending digit order.

Use the 00zv prompt manifest byte for byte, SHA-256 `c03da78669f8f3e0762ce0871470310ef163bc338839a72fa9609dc700a3f991`. Generate up to eight unrestricted greedy tokens, stopping at EOS, on its 80 W4 items and eight separate plain-language items. Keep the 00zv leading-answer parser, including its whitespace, punctuation, case and decimal rules. Save the input, answer candidates, logits for the ten digits, unrestricted first token, generated IDs, literal decoded text and stopping reason as applicable. Reconstruct scores from raw rows and decoded IDs. Cross-check the two controls with W4 and 00zv on overlapping IDs and depths. Report disagreements. Do not substitute archived points for current measurements.

## Decision about retention

Baseline-correct retention divides the number of prompts correct at both one pass and the chosen depth by the number correct at one pass. Compute it separately for each checkpoint, since the siblings can initially answer different questions correctly. Gains on previously incorrect prompts contribute to overall accuracy. Show native and deep accuracy, recovered answers, lost answers and the signed accuracy change, including breakdowns by seed and task. Native accuracy is shared across all regular rules by construction. The practical cost is the loss of correct answers at a specified depth. Keep the eight hand-chosen plain-language questions descriptive and separate.

A regular rule qualifies as keeping answers like the recurrent reference if its retention is within ten percentage points of the recurrent model or better on **both** scoring panels at **both** +42 and +762 calls. Ten points allows at most one additional loss per ten initially correct answers. The early and late endpoints avoid calling an early plateau lasting retention. Estimate each gap as regular minus recurrent. Use 10,000 prompt bootstrap resamples with replacement within seed and task, RNG seed 20261122. Reuse draws across compared rules and depths within each panel and recompute numerator and denominator on each draw. Use two-sided 99% percentile intervals for the four gaps per rule. Requiring all four endpoints to pass and adjusting for five candidate rules makes a positive declaration conservative. Require all four lower bounds to be at least −10 percentage points. If any upper bound is below −10, record which requirement failed. Otherwise report the comparison as unresolved. These intervals do not give simultaneous coverage for every estimate.

Give Wilson 95% intervals for descriptive success rates and paired 95% bootstrap intervals for changes. Report counts and denominators. Show how results differ by question type. The four seeds select prompts and the recurrent starting state. They do not represent independently trained models. The two releases also differ in architecture, parameter count and training. Describe the tested rules and templates when interpreting the result.

## Precision and provenance

Run only in one private, Internet-enabled Kaggle notebook with two Tesla T4s, using FP16, equal-length unpadded inputs, math attention and disabled KV cache. Compare full-vocabulary logits on W4's fixed reference prompt, seed 101, with native FP16 at one and two passes for each regular slice and at one and four for the recurrent model. Include a native FP16 check at +762. The native regular check explicitly expands the layer list. Require absolute error ≤ 0.025 + 0.002 times the absolute native logit. Compare with independently loaded FP32 weights at regular native depth and at recurrent depth four, using identical initial state. Require cosine ≥ 0.999 and RMSE ≤ 0.15. Record diagnostic FP32 agreement on the same prompt at +762 per rule. It cannot establish precision for every prompt. Reject nonfinite measured logits, record validation failures and report missing cells if recovery is impossible. A retry for execution failure must preserve the hypotheses, panels and scoring. Record any implementation changes.

## Figures and editorial decision

Plot correct counts on the two scored panels against matched extra calls. Include all five regular rules and the recurrent reference. Under the curves, show the literal France completions at eight and 128 passes for every rule. Provide a pass-count plot and a task breakdown. A qualifying regular rule merits a section describing its cost and which answers survive. If none qualifies but placement materially changes the results, narrow the earlier caption to the measured six-layer intervention and explain the variation. If the five regular rules behave alike at shared cost, the original example can stand with its layer choice identified. Do not use the France prompt to decide the claim.
