# K6 native-depth Mac and Kaggle parity

Can a two-T4 Kaggle notebook reproduce the Mac’s greedy token IDs on the four checkpoints left open by M0? This is a standalone check of clean inference. The fixed sources come from Code Pointer commit `e796c20ca2d97df9b9d240513d1421f182c4dcf9`. The session request supplies K6’s design. P1 and P3 in 00zze describe the original M1 and M5 interventions.

| Checkpoint | Hugging Face revision | Native passes | Transformers |
|---|---|---:|---|
| tomg-group-umd/huginn-0125 | bb6621b65e90b6a4b9b29ef88dc83866d450470c | 32 | 4.55.0 |
| Nanbeige/Nanbeige4.2-3B | b82e54bd609793562a75cbf9337970a93369eab5 | 2 | 4.45.1 |
| SandyResearch/parcae-1.3b | 517f8e6add927e3d73e15beec13a5b500537b9cc | 8 | 4.55.0 |
| nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 | ee517dd388a9b348890ae1e00dacc5eb4d0c750d | 2 | 5.24.1 |

Parcae uses the tokenizer at `6247b5d0592876b73660f34c2dd16c9db9e9045c` and the authors’ package fix at `0425c34129553f10484b9be38036ce8e9b121d09`. Use PyTorch 2.11.0 with FP32 weights, activations and math attention, except for Nanbeige’s native eager FP32 attention. Load one model per subprocess in its own Kaggle install. On the Mac, use M0’s recorded environments serially. On Kaggle, place the weights on T4 devices only and split the models that exceed a single card’s usable memory. Record actual parameter placement, runtime versions and memory.

## Fixed prompts and controls

The prompt manifest has SHA-256 `c82e1b5d50c5b87241f9217d43f67ea8febb8f8ce1193ef8b55fb6fdfa844467`. The units are the requested prompt occurrences, including repeated text from distinct protocols. Report each panel separately as well as the pooled model denominator.

- All four checkpoints get M0’s three plain clozes. Nanbeige also gets all three in M0’s no-thinking chat format, including its exact instruction line.
- Huginn gets old and new prompts from the first 20 pairs in file order on which both archived M1 native top tokens equal gold. Include the France and Japan display separately regardless of eligibility. Reuse each pair’s seed, including 690179735 on the display. The 42 historical observations are next-token IDs in FP16. Compare them separately from the requested FP32 completion gate.
- Huginn and Nanbeige each get all 100 M5 clean inputs in file order. Nanbeige uses M5’s no-thinking chat template without M0’s instruction. Use M5 seed 17, 512 positions for Huginn initialization. Compare the 20 available M5 Huginn completions under M5’s archived newline/EOS truncation. The remaining 80 Huginn and 100 Nanbeige growth rows have input IDs but no saved completions.
- Use seed 17 on the M0 clozes. Reset the initial state on each decoding forward. Run greedy argmax without a KV cache, allow eight new tokens, and keep the first tokenizer EOS if emitted. M0’s native smoke test continues across newlines. Match archived input IDs and compare every available historical completion or top token on the relevant panel. Generate missing Mac outputs and full first-step vocabulary logits on MPS. M0’s saved FP32 sequences serve as the reference for its archived rows, with a replay check.
- Huginn accepts an explicit initial tensor. On MPS draw the pinned model’s FP32 native state at the requested seed and shape (current length for M0, 512 for M1 and M5). Export the needed prefix losslessly. Use identical bytes at both devices on each forward and verify SHA-256. Parcae also samples a state in its native forward. Preserve M0’s batch-one draw on MPS and replay its bytes on CUDA through the initializer. Record seed, generation and execution devices. If Huginn cannot share states, retain the evidence and compare native top-1 histograms with eight seeds per prompt, the registered seed plus offsets 0 through 7 on each backend. Distribution agreement is the mean per-prompt histogram overlap (sum of minimum counts divided by eight). At 95% or higher label that result “matched in distribution only.” A shared-state run needs no seed sweep.

## Gate and interpretation

The primary gate uses exact continuation IDs including EOS. At least 95% must agree within each complete model panel pooled over its requested prompts (138/145 Huginn, 101/106 Nanbeige, 3/3 each for Parcae and Dory). Report the maximum absolute difference across the full vocabulary of the first next-token logits over every paired prompt, with the prompt ID, vocabulary index and both values. Require finite logits, matching tokenizer inputs, coverage of the entire registered panel, and verified shared state for a pointwise verdict. Distinguish a failed gate from missing device evidence. Stop at the parity result for each model. There is no subsequent intervention. Record notebook hours and allocated T4 device-hours separately, including setup and failed attempts when durations are available.

Clean inference can check the native baseline behind M1 and M5. It cannot establish a swap latency, recovery rate, perturbation norm, later-depth break or JVP curve. M8 studied Ouro and Qwen. None of the K6 checkpoints tests its repair statistics. Preserve raw tokens, FP32 logits, timing and environment receipts so the figures and summary can be recomputed without loading weights.
