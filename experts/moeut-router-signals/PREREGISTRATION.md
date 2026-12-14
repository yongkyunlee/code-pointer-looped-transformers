# Router signals in a looped MoE: early exit, expert cache and domains (E2, E3, E4)

Frozen 5 December 2026, before model execution. One Kaggle notebook (GPU T4 ×2) runs all three on MoEUT 244M and 1.04B at their native 9 passes, using the pinned checkpoints, tokenizer, training code and C4 validation stream of [moeut-routes](../moeut-routes/spec.py). The gate requires the native NLL of validation windows 0 and 1 to equal the archived values from [moeut-depth](../moeut-depth/PREREGISTRATION.md) to 1e-9 relative.

## E2: router confidence as an exit signal

**Data.** The first 32 C4 validation windows (32,768 targets).

**Signals per token and pass.** From the native head after every pass: top-1 probability, top-1 token and NLL of the target. From the MLP routers, averaged over the physical layers of the pass: mean gate weight of the selected experts, margin between the k-th and (k+1)-th gate, entropy of the normalized gate vector, and overlap (intersection over union) of the selected set with the same layer's set in the previous pass.

**Exit rules.** A token exits at the first pass where the signal passes a threshold and is scored with the head at that pass. Directions are fixed in advance: exit when top-1 probability, mean gate weight, gate margin or route overlap is at least the threshold, or when gate entropy is at most the threshold. Thresholds are the 2nd to 98th percentiles of each signal over all tokens and passes, in steps of 2. Baselines: a fixed pass for every token (1 to 9), and an oracle that exits at the first pass from which the top-1 token no longer changes through pass 9.

**Measure.** For each rule and threshold: mean passes used, mean NLL and agreement of the top-1 token with pass 9.

**Prediction.** If router confidence tracks the prediction, at least one router rule reaches the pass-9 NLL plus 0.05 nats with fewer mean passes than the best fixed pass. Top-1 probability is the comparison an early-exit system would use anyway; router signals are useful only if they come close to it.

**Figure.** Mean passes against mean NLL, one curve per rule, fixed-pass points and the oracle.

## E3: expert cache hit rate, looped MoE against regular MoEs

**Models.** MoEUT 244M and 1.04B (MLP experts only), Granite-3.1-1B-A400M and OLMoE-1B-7B-0924 (Hugging Face, router logits from the forward pass, top-k as configured).

**Data.** The same 4 C4 validation documents of at least 1,024 tokens for every model, re-tokenized with each model's tokenizer and cut to 1,024 tokens.

**Simulation.** Decode order: token by token, and inside a token every layer call in execution order requests its k experts. The key is (physical layer, expert); MoEUT's repeated passes reuse the same physical layers. A least-recently-used cache holds C experts, with C at 5, 10, 20, 40, 60 and 80% of the model's stored MLP experts. Report the hit rate, and distinct experts per token against stored experts.

**Prediction.** At the same cache fraction, MoEUT's hit rate is lower than the regular MoEs' because its repeated passes ask for new experts, unless repeated passes share most experts within a token.

**Figure.** Hit rate against cache fraction, one curve per model; bars of distinct experts per token as a share of stored experts.

## E4: domain and pass in the expert sets

**Data.** Four domains, 32 sequences of 256 tokens each: C4 prose (validation documents after the E2 windows), Python source (standard-library files of the run's Python 3.11, sorted by path), JSON (package metadata files shipped in the Kaggle image, sorted by path) and math word problems (GSM8K test questions, in file order).

**Measure.** For each pass, a multinomial logistic regression (scikit-learn, C = 1) predicts the domain from the token's multi-hot MLP expert set, trained on 24 sequences per domain and tested on the other 8. A second regression predicts the pass (1 to 9) from the same sets, using the same split. Report test accuracy by pass. For each expert and pass, the domain whose tokens select it most often relative to that domain's token count.

**Prediction.** Domain accuracy is high at every pass, and pass accuracy stays near the 72 to 77% reported by R1. If domain accuracy falls at later passes, later passes compute something shared across domains.

**Figure.** Domain and pass accuracy against pass; a pass × expert heatmap colored by preferred domain for the first physical layer.

## Caveats fixed in advance

Exit is simulated at the head only. Later tokens still read the exiting token's later-pass states, which a real per-token exit would not provide. The regular MoEs differ from MoEUT in data, size and tokenizer.
