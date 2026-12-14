# Training a regular Transformer to repeat its middle pair

W1 found a large loss when a single-pass maze model repeated layer five. T4 found much higher scores when the same weights repeated their last pair. This control asks whether a stack with distinct input and output blocks can tolerate extra depth when it learns to repeat its middle pair during training. Freeze the design and runnable notebook in Git before starting any model run. Use one private Kaggle notebook with Internet enabled and two Tesla T4 GPUs.

## Training and extension

Numbers identify physical blocks within a checkpoint. A superscript gives the number of consecutive traversals of a pair. Read the output only after the complete schedule, including any tail. The eight-call measurement and the 32-call measurement use the same final weights.

| Model and extension | Eight calls, including training | 32 calls |
|---|---|---|
| Trained middle pair, six distinct blocks | 1,2 (3,4)² 5,6 | 1,2 (3,4)¹⁴ 5,6 |
| T4 tied, two distinct blocks | (1,2)⁴ | (1,2)¹⁶ |
| T4 single pass, middle pair | 1,2 (3,4) 5,6,7,8 | 1,2 (3,4)¹³ 5,6,7,8 |
| Same T4 single-pass checkpoint, last pair | 1,2,3,4,5,6 (7,8) | 1,2,3,4,5,6 (7,8)¹³ |

Reuse W1's input embedding at absolute calls 3, 5, 7 and every later odd call. Blocks 3 and 4 start at the same position in the two middle-pair rules. Choosing blocks 4 and 5 would put W1's recall between the pair members. Preserving the original tail leaves the single-pass stack with four blocks after its middle pair and the repeat-trained stack with two. The arm comparison changes the number of distinct parameters as well as the training exposure to repetition. Publish parameter counts. The two single-pass rules isolate the effect of the test-time schedule on identical weights.

Train only the six-block model, once per task and seed, for 16 fits. Within each seed copy W1's initial odd/even blocks into all corresponding positions and match the embedding and head. Use seeds 1729 through 1736 inclusive. Each training batch gets eight forward and eight backward block calls and one loss at the final output. Use W1's AdamW, cosine schedule from 0.001 to 0.0001, gradient-norm clipping at 1, FP16 autocast, FP32 master weights and dynamic loss scaling. Count attempted updates and record skipped optimizer steps for each seed. Train to the scheduled final batch without checkpoint selection.

- Maze models have width 48. Use W1's 3,600 ordered batches of 32 on 9×9 grids. Weight positive path cells by 3 in binary cross-entropy.
- Addition models have width 32. Use W1's 1,400 ordered batches of 32 with eight-bit operands, planted carries of one to six columns, and unweighted binary cross-entropy. Each block attends to the current and preceding columns.

## Sources and paired items

Use T4 training commit `904c5b9ffefbc53ef61d0dcb50d1b427acb20c4c` and the archive committed at `24152c15984e0916fe1e9dfcd2763e0ff448c38a`. Require archive SHA-256 `94dcbbdf18d6408d476c7f7a842037afaa5bf7789df7a7716eff38777afad49e`. Verify the archived source index against Git, the checkpoint hashes against the manifest and completion receipts, and the task, seed, recipe and source of each reused checkpoint. Load the final tied and zero-penalty weights for inference. Use W1 training commit `752bdcd26d75106b7a825517a8145837b3520f91`, maze source `7decdbc685f366453c4ad3665472a4d3ae08d4b9` and recipe helper `d6d99ab1be99b94b541f49009f2f61d6e88266fb`.

Evaluate W1's split `recipe-robustness-test` with data seed 0. All four schedules see the same items in the original order and batch sizes. The primary maze set contains 128 held-out 17×17 boards. Calculate route F1 for each board and take the mean. The parallel addition outcome uses 128 held-out 24-bit sums with a four-column carry, arranged in 64 matched pairs. Count a sum as correct only if every bit, including overflow, matches the target.

Keep the W1 native panels of 9×9 boards and eight-bit sums. On 128 larger 25×25 boards report F1, exact solve rates, and the fraction newly solved or spoiled at 32 calls. On the twelve-column carry panel report exact-sum accuracy, gains, losses, and the fraction of matched pairs for which the model gets the distant bit right on both members. Secondary outcomes cannot change the maze classification.

## Estimates and decision

Within each task, panel, schedule and seed compute the eight-call score A, the 32-call score B, and Δ = B − A. Compute the seed's retention as B/A and report the mean of the eight ratios. If a denominator is zero, retain the seed's absolute scores and mark the across-seed retention undefined. Report paired differences in Δ for trained middle minus tied, trained middle minus single-pass middle, and trained middle minus single-pass last. Report the single-pass last-pair scores alongside the middle-pair scores. Give per-seed tables.

Use two-sided 95% Student t intervals across the eight paired training seeds (7 degrees of freedom), conditional on the shared test items. For the individual seed intervals, resample whole boards or whole matched carry pairs jointly across models and depths 2,000 times. Addition differences are reported in percentage points. No multiple-comparison adjustment is used for these descriptive intervals. The decision below uses one prespecified maze contrast.

Let [L, U] be the paired 95% interval on trained-middle Δ minus tied Δ on the 17×17 boards. Apply these rules to unrounded values.

- **Training to repeat closes the gap** if L ≥ −0.05 and U ≤ +0.10. This puts the full interval inside ±0.10 F1 and excludes values below −0.05.
- **Gap remains** if U < −0.05.
- **Unresolved** otherwise, including a clear advantage for the repeat-trained arm outside the specified bounds.

The lead figure will give absolute eight- and 32-call scores for the four schedules and the paired comparison. Judge the post's visual claim against the controlled measurements, including the individual seeds. A successful classification of a difference in mean changes alone does not establish a behavior unique to looped models. Interpret the addition outcome separately.

## Evidence and precision

Save raw predicted and oracle masks with item IDs and input hashes, per-batch hashes and counts for each new fit, initial module hashes, final checkpoints, source and run receipts, and raw reference logits. On the first eight native items compare native forward with explicit FP16 at eight calls, and compare explicit FP16 and FP32 at eight and 32 for every rule. Require exact native/explicit FP16 equality at eight, finite logits, at least 98% decision agreement, and maximum absolute error ≤ 0.05 + 0.02 × max absolute FP32 logit. Use FP16 masks for registered outcomes.

On all tiers count item-level discrepancies with T4's original masks for every reused checkpoint at eight calls and for tied and regular last-pair at 32 calls. Verify archive integrity, original checkpoint bytes, source and seed pairing, and replay the ordered training inputs and targets locally before publishing. Rebuild scores and figures from raw masks. Stop the audit on an integrity failure. Preserve all measurements if a precision check fails or an unchanged T4 schedule gives different predictions. Report the numerical decision and mark the conclusion unverified in that case. Log technical reruns with their causes. Keep the design fixed across versions.
