# W4 follow-up · Sibling completions

Freeze before running the private Kaggle notebook or consulting W4 scores for selected items. The published W4 aggregate and task-level results are known. W4 measured which digit ranked highest, and separately recorded the unrestricted first token. The additional measurement here is the text produced when the models can choose any token at every step. A leading space can precede the correct answer. A model can also prefer the right digit among ten and start writing something else.

## Models and inference

Use W4's adapter from Code Pointer commit `17e2d9bfe3dbfb8493330cbe9db401e3310270b7`. Load the mean-four [recurrent Llama](https://huggingface.co/smcleish/Recurrent-Llama-3.2-train-recurrence-4/tree/c466903f9ab35d827438d6a3fffcca95c47a5c1e) and [regular post-trained sibling](https://huggingface.co/smcleish/Llama-3.2-non-recurrent-posttrained/tree/004e96ace360c1a37c08f4555227136e845087b3). Pin weights, config, tokenizer and recurrent source to those SHAs. The recurrent path runs four layers before and four after the six-layer block. The regular path runs zero-indexed layers 0–5 once, repeats layers 6–11, then runs layers 12–15 once. One pass is native depth for the regular sibling. Each additional pass adds six layer calls in either model.

Run 1, 2, 8, 32 and 128 passes, at the same depth for every token of a continuation. Use raw prompts, no BOS or chat template, and W4's equal-length unpadded FP16 math-attention path. Retain W4's fixed positional initial-state draws for the panel seeds. On both models greedily append the argmax over the entire vocabulary, with no forced digit, targets, stopping strings, sampling, repetition penalty or KV cache. End at the tokenizer EOS or eight new tokens, whichever comes first. Archive the generated IDs including EOS. Decode without cleanup and strip only terminal EOS. Eight tokens allow spaces, short answers, and some follow-on material while keeping the 128-pass measurements tractable. An eight-token prefix does not measure long-form quality.

Run one worker per GPU in one private Internet-enabled Kaggle notebook with two T4s. Before scoring, compare the full-vocabulary logits to native FP16 at one and four recurrent passes or one and two regular passes. Require FP16 elementwise absolute error ≤0.025 + 0.002 times the magnitude of the reference logit. Compare to native FP32 at four recurrent passes or one regular pass, requiring cosine ≥0.999 and RMSE ≤0.15. Use W4's fixed reference prompt and common input state. For regular depth two, reference inference literally expands the native layer list. Require finite logits at all exits and token steps. Record actual configuration, software, validation values, raw data and executed source. A software or hardware failure can be repaired in the same notebook. Document changes and do not discard valid difficult prompts.

## Prompt and display selection

Start with W4 corpus SHA-256 `fa74443d57433f5951b181526adf25b4c28009abe7443a7384c08ea700039725`. For seeds 101, 202, 303, 404 and tasks arithmetic, lookup, sorting, indexing, number the seeds and tasks from zero. In each seed/task cell, take the five gold digits of parity (seed index + task index) mod 2. For each digit, keep whichever of its two W4 prompt IDs has the smaller SHA-256 digest of its UTF-8 ID. This yields 80 unique prompts, 20 per seed, 20 per task and eight per answer digit. Stratification limits deep-generation cost without selecting on observed behavior. The same prompts and seeds go to every model and depth.

Display one W4 question per task, from the seed whose index equals the task index. Take the selected ID with the smallest digest of `display/` followed by the ID in that cell. The four IDs are `101-arithmetic-18`, `202-lookup-08`, `303-sorting-15`, and `404-indexing-06`. Add `plain-01` and `plain-07` to show a familiar fact and reading a fact from the prompt. Keep every display row even if uninformative. Show identical questions beside both five-column grids. Use a visible check or cross for the full scored completion. Print up to the first 24 Unicode characters, mark omitted suffixes with an ellipsis, show line breaks and empty responses explicitly, and keep the unshortened outputs in the archive.

The following eight prompt endings and expected words are fixed. Consecutive pairs share a panel seed in the order above. They are distinct purpose-chosen examples, not a random language benchmark.

| ID | Exact prompt | Accepted word |
|---|---|---|
| plain-01 | The capital of France is | Paris |
| plain-02 | The day immediately after Monday is | Tuesday |
| plain-03 | Mira keeps a brass key in a jar. The key is in the | jar |
| plain-04 | The opposite of north is | south |
| plain-05 | A triangle has how many sides? Answer in words: | three |
| plain-06 | The first month of the calendar year is | January |
| plain-07 | Lena puts the green pen in a box and the red pen in a bag. The pen in the bag is | red |
| plain-08 | The largest planet in our solar system is | Jupiter |

The frozen prompt manifest SHA-256 is `c03da78669f8f3e0762ce0871470310ef163bc338839a72fa9609dc700a3f991`. The full design requires 880 continuations, with distinct matched W4 and plain-language panels.

## Scoring and estimates

Strip leading whitespace from the decoded continuation. Match the first ASCII alphanumeric sequence at the start, requiring the end of the string, whitespace or one of `.,!?;:` immediately after it. Compare its lowercase form to the single accepted answer. If the candidate is numeric, reject an immediately following period and digit, so a decimal cannot pass as its integer part. W4 accepts only its exact one-digit answer. Empty output, later corrections, answers embedded in prose and other formats miss. Trailing explanation after an accepted answer is permitted. This is an immediate-answer score. An off-format continuation may make a correct statement later.

Primary comparison on 80 W4 items: change in completion accuracy from one to eight passes for each checkpoint, and the recurrent change minus the regular change in percentage points. Say that W4's direction reproduced if recurrent accuracy rose and regular accuracy fell. Separately report whether the paired interval for the difference excludes zero. At every depth, compare the current digit argmax, unrestricted first token and parsed completion with archived W4 choices on matching IDs. Report mismatches in rerun predictions, and the paired count of agreement and disagreements between the completion and W4 correctness. Equal aggregate scores can conceal different items. Use archival forced-digit rates from all 320 to measure whether the sampled questions reflect W4. No archive supplies eight-token completions on the other 240 questions.

Estimate accuracy by depth, model and seed with Wilson 95% intervals. For paired changes at 1→8 and 8→128 calculate gains/losses within models and the difference in change across models. Bootstrap 10,000 times within seed and W4 task with shared draws across compared conditions, RNG seed 20261122. Report percentile 95% intervals, per seed and pooled. These intervals describe variation across prompts of these templates conditional on the two checkpoints. Plain-language scores are descriptive and separate. Compare the frozen display rows with their own full panel at every depth and with the full W4 digit scores where available. A display contrast absent from the full set is a finding about the figure. Two supporting charts show free answers versus W4's restricted digit ranking and paired differences by seed.

The target mean of four describes a training distribution with an unknown maximum. The sample varies inference depth at fixed difficulty. Retention can support a claim about extra passes on these items. A plateau or decline alone cannot establish the hardest task encountered during training or prove a limit on problem difficulty. The releases also differ in the input adapter, training procedure and parameter count. Report these limits with any positive or negative result.
