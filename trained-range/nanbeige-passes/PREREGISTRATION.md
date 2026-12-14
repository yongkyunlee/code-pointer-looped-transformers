# Nanbeige tool calls at one through four passes

Frozen before the first Kaggle evaluation, November 22, 2026. Wave 1.5 W6 follow-up to A3.

## Checkpoint and intervention

Evaluate only the released Nanbeige/Nanbeige4.2-3B. The release identifies the license as Apache-2.0. Pin weights, tokenizer, configuration and remote Python to b82e54bd609793562a75cbf9337970a93369eab5. Use Transformers 4.45.1 with trust_remote_code. The technical report describes pretraining from scratch with two passes through the shared stack, followed by agentic SFT and RL. The release has 22 physical decoder blocks, separate KV slots for each pass and a normalization after each pass. Set model.config.num_loops to 1, 2, 3 or 4, from a fresh prompt cache every time. Hold weights fixed. This gives 22, 44, 66 or 88 block calls per token. [Release](https://huggingface.co/Nanbeige/Nanbeige4.2-3B/tree/b82e54bd609793562a75cbf9337970a93369eab5) · [Technical report, sections 2 and 3](https://arxiv.org/html/2607.22083v1)

## Paired questions

Primary outcomes are W6 exact-call accuracy at three minus two and four minus two passes. We expect that extending past two may lose calls. Report gains and null results by the same rule. Measure one pass for context. Secondary outcomes are unconditional JSON validity, correct name and correct argument object. Ask whether harder transcripts benefit more by subtracting the W6 change from the harder-task change within each seed. Show direct/manual and zero/two-example results at every depth. Any further breakdown is descriptive.

Repeat all 192 W6 courier prompt bodies from the original generator at 7cb82d88cf4f63c2363052391268596e94a42a95. Seeds 1729–1732 each supply two shipments, three sources of argument IDs, two service outcomes, two wordings and two example settings. Add 192 matched bookings with three multi-step tasks in place of W6's three argument-source conditions. Follow two label exchanges and consult a manifest, join a ticket to a seal to a parcel to a depot, or filter and rank offers by carrier, available capacity and rank. Keep the eight gold bookings and carrier-error pairs fixed. A deterministic oracle must recover each harder target from the supplied turns. Examples come from separate shipments and stay fixed within each task and wording comparison. Record the effect of these particular examples and the context they add.

The model generates the final tool call after supplied observations. Fixing the earlier turns pairs the decisions across depths and isolates the measured change from errors on earlier turns. These tasks test a longer dependency or more selection rules, with different text and lengths. Their relationship to Nanbeige's training examples is unknown. The checkpoint has no matched regular twin.

## Prompt and scoring

Submit each literal prompt body in one user message through the pinned non-thinking chat template, with an empty closed thinking prefix and no native tool schema. This preserves the original single-line JSON request across families. Decode greedily and freely, with EOS, first completed nonblank line or 48 new tokens as in W6. Score the retained line with the byte-identical W6 parser. Extra non-JSON text on the line fails. A valid object can earn name or arguments separately. Exact requires the two expected top-level keys, correct name, exact integer arguments and no duplicate keys. Retain raw decoded text, token IDs, termination reason, prompt hash and gold for every trial. There are 384 inputs at each pass count and 1,536 generations overall.

## Hardware and validation

Use one private Kaggle notebook, Internet on, two T4s, FP16 inference. Assign each seed to one GPU for all four depths and keep batches fixed. Before the sweep, both workers must pass the same independent checks on two off-test texts of unequal lengths. At all four depths, compare final-position full-vocabulary logits for left-padded batched prefill and one forced cached decode step with separate unpadded FP16 full-prefix native forwards. At the untouched two-pass default, also compare to a fresh FP32 copy through native eager full-prefix forwards on the Kaggle host CPU. Record forward-hook traces of the 22 blocks in order and inspect the cache length and number of slots at every depth. For each vector require finite logits, centered relative RMS error ≤0.025 and KL(reference || actual) ≤0.005 against FP16, and ≤0.08 and ≤0.03 against FP32. Save logit vectors and top-token identities. A gate failure stops measurement. Technical repairs must retain the gate and questions and be documented.

## Estimates and figures

For each fixed setting, divide successes by all prompts in that setting within each seed. Average the four rates with equal weights. For depth/prompt contrasts and the difficulty interaction, difference paired rates within seed first. Give each seed value and a two-sided 95% Student t interval (3 degrees of freedom) around the four-seed mean. Preserve unbounded interval endpoints in the estimates. The seeds vary the synthetic shipments at one checkpoint. Prompt variants repeat those shipments. Treat small differences and multiple secondary comparisons descriptively.

The main chart plots exact rates over one to four passes, with W6 and harder calls aligned, two passes marked, and JSON/name/argument rates below. Supporting charts split the fixed prompt arms and the three harder tasks. Rebuild counts, intervals and figures from the complete prompt-by-depth grid, and numerical checks from the saved logit vectors. An incomplete sweep does not yield the planned comparison.
