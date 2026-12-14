# MoEUT expert routes

Frozen before any model forward. Does the timing of expert selection predict when a token’s next-token prediction settles? Does preserving an early route impair multi-step tasks? How often does a small change in one hidden state change later routes or the final greedy token?

## Checkpoints and validation

Use the C4 releases at `552584d4db191b9dfe2f9200f822e178e3cac2ed`, the training repository at `521093a88007524b7ec9112be78769eb0d7c465f` and the standalone release at `87f04973d3db3ad7cb4ca67a0750241e40210d3c`. Restore the training implementation and its SentencePiece model. Use the training implementation's native Triton CVMM. [Weights and tokenizer](https://huggingface.co/robertcsordas/moeut_training_checkpoints/tree/552584d4db191b9dfe2f9200f822e178e3cac2ed) · [Training source](https://github.com/RobertCsordas/moeut_training_code/tree/521093a88007524b7ec9112be78769eb0d7c465f) · [Standalone source](https://github.com/RobertCsordas/moeut/tree/87f04973d3db3ad7cb4ca67a0750241e40210d3c)

| C4 checkpoint | Physical layers × groups × repeats | Table 1 perplexity |
|---|---|---|
| 44M development | 2 × 1 × 8 | 18.30 |
| 244M | 2 × 1 × 9 | 13.24 |
| 1040M | 4 × 1 × 9 | 10.90 |

Run 44M first. Both larger checkpoints must then pass before either starts the experiments. Run in FP16 autocast with FP32 master weights, on two T4s, one large checkpoint per device. Check finite logits and routing scores. Require absolute error at most **0.025 nats/token** against log of the published perplexity. This allows about 2.5% relative perplexity error. Use the authors' pinned English C4 validation shard, SentencePiece document suffix, 1,024-token contexts, 0.005 split fraction and complete native batches of 64. These settings yield 960 independent contexts and 983,040 scored tokens. Smaller GPU batches retain all these contexts. [Table 1](https://arxiv.org/html/2405.16039v2#S3.T1) · [C4 validation code](https://github.com/RobertCsordas/moeut_training_code/blob/521093a88007524b7ec9112be78769eb0d7c465f/tasks/c4_transformer.py)

On 100 fixed 40-token prefixes, compare every vocabulary logit at every position byte for byte between native and recording forwards. Check the ordered physical-layer and repeat coordinates, all three router sites, and at least one native Triton CVMM launch. Save the final-position vocabulary vector for each prompt with its input IDs, dtype, and batch geometry for Mac parity. Stop on any gate failure. Preserve partial measurements and the failed condition.

## Text and seeds

Use C4 at `1ddc917116b730e1859edef32896ec5c16be51d0`. Take the first 100 usable documents starting at zero-based line 3,000 in validation shard zero. Read 40 tokens plus the following target. Require eight whitespace words, no unknown ID, and exact round-trip of the 40-token prefix through the released tokenizer. The gate stream ends before line 3,000. The 100 serialized rows have SHA-256 `2664c18bda1d2b57efaefab69f838ed25a318afdeb9a36979a29b8b6ddf4d7e8`. Use the same texts and eighth-token nudge for M9. Fit on 128 other documents starting at line 6,000. Evaluate the lens on 16 further documents starting at line 8,000. Base seed 1729 fixes task generation, lens initialization and controls. Seed word shuffles and nudge directions by document index. Share each nudge direction across magnitudes.

## R1 itinerary

For every visit, save the selected MLP IDs, all raw router scores and selected weights, and the same fields for value and output attention projections per head. Use actual call order. Expert IDs are local to a physical layer. For the primary analysis compare the first physical layer with its own last visit. The route settles at the first visit starting a suffix of Jaccards ≥0.8 to that final set. For prediction, use the first repeat starting a suffix whose unrestricted greedy next token equals the native final greedy token. Read out at the end of each whole group. The final readout is the native head.

Fit one residual rank-16 affine translator per intermediate boundary to the final distribution by forward KL with the frozen output head. Use 2 passes through the fit documents, batches of four, AdamW at 0.001. Report both the tuned and identity logit lens and check-set KL. If fit is nonfinite or fails to improve aggregate check KL, label the tuned lens unavailable or inferior and use the identity lens as fallback. Report Spearman correlation and median paired prediction-minus-route lag on clean text and on deterministically shuffled whitespace words. Shuffle the words of each fixed prefix, retokenize, and use up to 40 actual positions. Support requires correlation >0.4 and positive median lag. Absolute correlation ≤0.1 or every route settling on visit one refutes the timing hypothesis. Other outcomes are inconclusive.

Permute whole token expert sets independently at each visit to preserve exact expert frequencies, set sizes and within-set dependencies. Repeat 100 times and report chance Jaccard to the final set by visit alongside observed Jaccard. Fit a multinomial logistic classifier to multi-hot expert sets from the first 50 documents, test on the last 50, and compare with uniform visit accuracy. Display the MLP grid for token eight of the first two eligible documents, keeping all experts selected by either token and labeling their actual IDs. The settle map shows token counts with prediction on the horizontal axis.

## R2 freeze

For each model generate 64 items per task under seed 1729. Score copying three digits, single lookup, two-hop lookup and addition with an obligatory units carry by unrestricted exact greedy answer, including every answer token. Teacher-forced matches at every answer position are equivalent to exact greedy success. Separately score 64 held-out C4 prefixes by unrestricted next-token accuracy on their 40 targets and mean loss. Each task needs ≥60% by its own accuracy metric. Stop R2 for this model if fewer than two qualify.

Sweep every repeat v on each eligible task. Each physical layer anchors to its own visit v. In separate forwards keep those IDs and recompute native sigmoid gates, or keep both IDs and weights, from v through the end. Swap to another example’s randomly chosen prompt token at v only for the random arm. Use current scores for the borrowed set. The no-op applies the set-freeze computation only to positions with unchanged membership, using native ordering, and must reproduce all clean logit bits. Run the no-op sweep before scoring the three other arms. Primary contrast is early set-freeze excess NLL for two-hop and carry (separately) minus copying on the same model. Positive contrasts support task dependence, nonpositive contrasts refute that direction. Mark ineligible contrasts unavailable. Report NLL changes in nats/answer token and accuracy, per intervention and visit.

## R4 perturbations

After the first physical layer call add a Gaussian unit vector scaled to 0.005, 0.01 or 0.02 times the clean state norm at the eighth input token. Use the same 100 prompts. Save clean and perturbed kth-minus-(k+1)th raw-score margins, separately for MLP and each attention head, and set-change indicators at every position and pass. Evaluate the causal prefix as a negative control. The M9 curve uses unordered MLP sets and all 4,000 positions as denominator at each pass, relative depth (pass + 1) / total passes for zero-based pass. The first pass is recorded before the nudge. The answer is the last position's unrestricted greedy next token. Compare final versus second-pass route-change share at 1%. A positive difference supports growth across that interval. A flat or falling share supports stabilization. Between-family comparisons are descriptive.

## Records

Archive the fixed row IDs and hashes, validation block losses, reference logits, visit traces, lens predictions and parameters, eligibility and intervention scores, margins, change flags, logs, package versions, hardware, wall times and peak CUDA memory. Recompute summary and figures from those records. Report notebook wall hours and two times wall hours as allocated T4 device-hours, distinguishing both from Kaggle account billing. A notebook awaiting execution has zero K1 GPU hours and no measured scientific outcome. The notebook packaging follows sibling-completions at `df9ffd9ecba338411933b3d0c13faae412c8d1ba`.
