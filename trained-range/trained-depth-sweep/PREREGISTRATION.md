# Training depth and answer accuracy in released Llama siblings

Freeze this plan before the first full inference run. Compare public final checkpoints on generated language prompts. The maze fits tested training recipes on paths. These Llama checkpoints let us change the training depth distribution within one parent family, evaluate directly checkable answers and repeat the corresponding layers in the regular sibling. Wave 1 used 20 selected prompts across unrelated models. The [Wave 1 results](../../../markdowns/recurrent-pretraining/00zi_ouro-depth-sweep_results_claude.md) and the [experiment plan](../../../markdowns/recurrent-pretraining/00v_loop_viral_experiments_v2_claude.html#wave15) motivate the comparison.

## Training and test depth

McLeish et al. sampled a Poisson–lognormal depth and scheduled its mean during continued training on roughly 50 billion math tokens. The suffix denotes the **target mean**. The distribution has a tail, and the exact maximum depth seen by a released checkpoint is unknown. Different means also cost different amounts of training compute. We predict that checkpoints with a higher mean continue to gain accuracy at greater depth. A common early plateau or clear gains above the mean qualify that prediction. [Paper, including the Llama comparison in Table 5](https://arxiv.org/html/2511.07384v1#A3.SS3.SSS3)

Use the following immutable Hugging Face revisions. Each row gives the training reference for marking the plot.

| Repository | Revision | Mark |
|---|---|---|
| smcleish/Recurrent-Llama-3.2-train-recurrence-4 | c466903f9ab35d827438d6a3fffcca95c47a5c1e | target mean 4 |
| smcleish/Recurrent-Llama-3.2-train-recurrence-8 | 45f95e3b88202225e9f948db4441a188b38e7d15 | target mean 8 |
| smcleish/Recurrent-Llama-3.2-train-recurrence-16 | 157b949fdb897c0476551b8d27978310cd991268 | target mean 16 |
| smcleish/Recurrent-Llama-3.2-train-recurrence-32 | a5f6f126e9d9302445346844f1d7d29d111a06eb | target mean 32 |
| smcleish/Llama-3.2-non-recurrent-posttrained | 004e96ace360c1a37c08f4555227136e845087b3 | ordinary stack at 1 pass |
| ByteDance/Ouro-1.4B | 574fa66cb8bf5abdc979642d01cf2b79b16bfab1 | final training budget 4 |
| ByteDance/Ouro-2.6B | 1ed04250da1a9936042725d302e81c8fa2ab5abd | final training budget 4 |
| ByteDance/Ouro-1.4B-Thinking | 3aaa2224253a92ca45cf2e3d427c360e1ef9c93d | final base training budget 4 |
| ByteDance/Ouro-2.6B-Thinking | f1edd81e7ac41355db670500ceaf204e0f73af68 | final base training budget 4 |
| tomg-group-umd/huginn-0125 | bb6621b65e90b6a4b9b29ef88dc83866d450470c | mean 32 |

Test 1, 2, 4, 8, 16, 32, 64 and 128 passes for Llama and Huginn. Stop at 32 for Ouro, the deep endpoint in Wave 1 where accuracy fell. A recurrent Llama runs four prelude layers, a six-layer core per pass and four coda layers. Its regular sibling runs its first six layers once, then the original layers 6–11 (zero-indexed) for the chosen number of passes, then its final four layers once. The first regular point is native inference. Every extra pass adds six layer calls on each side. Total calls differ by two and the recurrent model has a learned input adapter. The regular control tests one particular reuse intervention.

The common Ouro ancestor trained for three trillion tokens at eight passes. Training then continued at four, including the 2.6B branch formed by stacking layers. Sixteen and 32 exceed the budgets described for either stage. [Ouro training schedule](https://arxiv.org/html/2510.25741v1#S4.SS3.SSS2)

Ouro and Huginn provide external contrasts. Their data, size and objectives differ. Ouro Thinking adds supervised reasoning training, and this benchmark does not elicit a chain of thought. An answer-ranking score here measures immediate readiness to answer. [Ouro releases](https://ouro-llm.github.io/) · [Huginn paper](https://arxiv.org/abs/2502.05171)

## Prompts and answer rule

Generate 320 distinct prompts in four 80-prompt panels with seeds 101, 202, 303 and 404. Each seed provides 20 arithmetic last-digit tasks, 20 named key lookups, 20 rank queries after sorting five digits and 20 positional lookups into an unsorted list. Each answer digit occurs twice within each seed and category. Corpus SHA-256 is `fa74443d57433f5951b181526adf25b4c28009abe7443a7384c08ea700039725`. These are corpus and initial-state seeds. There is one released checkpoint per condition.

All models get the same raw text ending in an equals sign. Verify that appending each digit adds exactly one token to the intact prefix and that the ten IDs are distinct. Primary accuracy selects the highest-logit digit among 0–9 (ties go to the smallest digit). Chance is 10%. Secondary accuracy requires the unrestricted most likely next token to be the gold digit token. A space counts as a miss for that endpoint. Forcing an answer digit reduces the formatting confound in Wave 1. A separate full continuation would answer a different question.

Use equal-length unpadded minibatches within seed. Where the recurrent model samples a state, use the same random initialization across depth and share positional noise within a seed. The model-specific initialization remains native in scale. Keep all prompts, all depths and all seed panels. Store input IDs, candidate IDs, ten logits and unrestricted argmax per measured row.

## Estimates and interpretation

- Plot pooled forced-choice accuracy at every tested depth on common axes for the four recurrent Llamas and the regular intervention, marking each mean and the native regular point. Report per-seed accuracy with Wilson 95% intervals. Provide task and external-model charts and an unrestricted-token sensitivity analysis.
- For each recurrent Llama compare its anchor with twice its anchor. Report paired gains and losses, the difference with a 95% percentile interval and a two-sided exact McNemar test. Apply Holm correction across these four tests. Also report descriptive changes to four times the anchor. Resample the same prompts across all compared depths and models, within seed and category, for 10,000 draws. Intervals describe prompt variation conditional on the checkpoint and task templates.
- For adjacent means m and 2m, estimate the larger-mean model’s gain from m to 2m minus the smaller-mean model’s gain on that same interval. Positive differences favor the training-depth prediction. Report 98.333% paired bootstrap intervals for the three contrasts (Bonferroni family level 95%). For the architectural comparison, estimate the mean-4 Llama’s change from one to eight passes minus the regular model’s change, with paired 95% interval and individual seed changes.
- To describe the plateau, report the earliest tested depth within three percentage points of a model’s best observed accuracy. This rule can include a transient peak. Show the whole curve to distinguish later loss from stable answers. Call a depth near its target if it lies between half and twice that target on this grid. The plateau estimate uses the test scores to select its reference. A zero change in accuracy can hide substitutions among correct answers.

## Execution and evidence

Run in one private Internet-enabled Kaggle notebook on two T4s. Use FP16 checkpoint inference and Transformers 4.55.0. Before measuring each checkpoint, compare the full vocabulary on a short validation input against its native FP16 forward at one pass and its anchor (two passes for the regular repeat check). For Llamas also compare against a fresh native FP32 load at the anchor, holding the recurrent initialization fixed. Require cosine at least 0.999 and RMSE at most 0.15. For Ouro and Huginn compare at depth one in FP32, requiring cosine at least 0.995 and relative L2 error at most 0.05. Log actual metrics, revisions, hardware and validation input. Check finite logits before scoring. Diagnose a failed validation or hardware run in a new version of the same private notebook and disclose any changes.

Archive raw measurements, validation receipts, logs and the executed sources. Locally audit complete grids, identifiers and corpus balance, regenerate all estimates from raw rows, plot the results and verify file sizes. Do not substitute published scores for missing measurements. Report a negative, ambiguous or category-dependent result wherever observed.
