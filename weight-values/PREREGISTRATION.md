# M13 · Weight values: does sharing change the numbers inside the core's weights?

## Question

The Recurrent Llama checkpoints and the regular Llama sibling descend from the same Llama-3.2-1B parent and were trained on the same data. McLeish et al. ([arXiv 2511.07384](https://arxiv.org/abs/2511.07384)) build the looped model from parent layers 0–3 (prelude), 6–11 (core) and 12–15 (coda), counting from zero, and drop layers 4 and 5. The core is then trained as a block that runs several times, while the prelude and coda still run once.

Compare each looped layer's weights with the regular sibling's layer that has the same parent. Does the shared core end up further from its sibling counterpart than the prelude and coda end up from theirs, and do the core's weights differ in size, extreme values or spectrum?

The prelude and coda are the within-model control. Both siblings continued training from the parent, so drift that both models share affects every layer pair. A difference that appears in the core pairs and not in the prelude and coda pairs is linked to the core's training role.

## Models

Revisions pinned in [../mac-setup/models.json](../mac-setup/models.json): `llama4`, `llama8`, `llama16`, `llama32` (Recurrent Llama trained at mean depth 4, 8, 16, 32) and `regular` (non-recurrent sibling). FP32 weights read from safetensors on CPU. No forward pass.

## Matrices

Per layer, seven matrices: q, k, v, o, gate, up, down. Raven's fused `attn.Wqkv` is split by rows into [2048, 512, 512] as in its `CausalSelfAttention.forward`. `mlp.fc` is split into halves: the first goes through SiLU (gate), the second is up. `attn.proj` is o and `mlp.proj` is down. RMSNorm gains (`norm_1`, `norm_2` against `input_layernorm`, `post_attention_layernorm`) are reported as a secondary, descriptive measure.

## Gate

For every looped layer and matrix type, the cosine similarity between the flattened looped matrix and each of the 16 sibling matrices of that type must be highest for the McLeish source layer. If q or k fail while the other five types pass, report it and use the five passing types for the pairing check; the measures below still use all seven. If any other type fails, stop and report.

## Measures

For each matrix W (looped) and its source S (regular sibling):

1. **Relative distance** ‖W − S‖_F / ‖S‖_F.
2. **Ratios** W/S of: RMS of entries; largest singular value σ1; stable rank ‖·‖_F² / σ1²; excess kurtosis of entries; share of entries with |w| > 6·std.

Group the pairs as core (6 layers × 7 types) and control (prelude + coda, 8 layers × 7 types). Summaries are per matrix type: the core median against the control median, and the share of core values above the control maximum.

## Predictions, written before measurement

- **P1, drift.** For `llama4`, the core's relative distance exceeds the control's for at least 5 of the 7 matrix types (median against median).
- **P2, depth.** The core's median relative distance, pooled over types, increases from `llama4` to `llama32`. The control's changes less in relative terms.
- **P3, values.** No direction is predicted for RMS, σ1, stable rank, kurtosis or outlier share. A difference is reported as a core effect only if the core's median log-ratio lies outside the control's range for that type in `llama4` and has the same sign in at least 3 of the 4 checkpoints.

## Limits

One parent, one training recipe, four checkpoints that may share most of their training. 6 core layers and 8 control layers per checkpoint, so no p-values. Weight values do not show what the layers compute. The result applies to retrofitted Llama-3.2-1B and is not evidence about Ouro or Huginn, which were trained from scratch.
