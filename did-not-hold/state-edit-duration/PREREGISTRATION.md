# M11b · State-edit duration in regular and recurrent Llama

M11 (`edit-thought-vs-memory`) stopped at its regular-Llama ROME gate, before any state edit ran. Its state-edit arms do not depend on ROME. This run measures only those arms, under the M11 definitions where they apply, on the same frozen fact panels. It is a new preregistration, not a continuation of M11's weight hypotheses. H3 to H6 of M11 stay untested.

## Question

A state edit replaces the hidden state of a prompt's subject tokens with a donor prompt's state at the same positions and depth ("The capital of France is" receives the subject state of "The capital of Japan is"). How many loops must the edit stay active before the recurrent Llama answers with the donor's answer? Does the recurrent Llama behave differently from its regular sibling, and does cutting its prompt input change the result?

## Models

Pins come from the local `models.json`, copied from question-swap.

- R-Llama: `smcleish/Llama-3.2-non-recurrent-posttrained` at 004e96ace360c1a37c08f4555227136e845087b3, 16 distinct layers.
- L-Llama4: `smcleish/Recurrent-Llama-3.2-train-recurrence-4` at c466903f9ab35d827438d6a3fffcca95c47a5c1e. Four prelude layers, a six-layer core run four times at native depth, four coda layers. The prelude output is added to the carried state on every core visit.
- L-Llama4-cut: L-Llama4 with the prelude output supplied to the core replaced by zeros on every visit strictly after the first edited visit. The carried state is untouched.

Both run on the Mac mini (Apple M6, 32 GiB) on MPS in FP32 with the math SDPA kernel. Huginn, Ouro and Qwen are out of scope for this run.

L-Llama4 starts from a random state (`state_init: like-init`). For each fact the seed is `stable_seed(fact id)` from prepare.py, and the base, donor and every edited run of that fact use the same seed.

## Data and eligibility

Use M11's frozen panels without changes: `edit-thought-vs-memory/facts.jsonl` and `donors.jsonl` for R-Llama, and `edit-thought-vs-memory/panels/llama4/` for L-Llama4. Verify their SHA-256 hashes against M11's `inputs.sha256` files before use.

The subject span is the set of tokens whose character offsets overlap the subject string. Base and donor must have spans of equal length at the same positions, and identical tokens outside the span. Facts that fail this check are excluded and counted.

A fact is eligible for a model when the unrestricted greedy next token at native depth equals the gold answer token for both the base and the donor prompt. Unlike M11, paraphrase success is not required, because state edits act on one prompt only. Report the subset that also met M11's paraphrase rule. A relation enters pooled results for a model only with at least 40 eligible facts. The primary comparisons use facts eligible in both R-Llama and L-Llama4. Pool relations with equal weight per fact.

## Gates (stop and report on failure)

1. Parity: on M11's 20 held-out prompts, the manual layer or loop replay matches native logits with identical top tokens, finite values and the M1 FP32 tolerance (0.001 absolute plus 0.0001 relative per logit).
2. No-op: replacing the subject span with the base prompt's own state, at every tested site, gives bit-identical logits to clean replay on the first 20 eligible facts.
3. Eligibility: at least one relation with 40 jointly eligible facts.

## Interventions

L-Llama4, native depth 4:

- Single visit v in {1, 2, 3, 4}: replace the span after core visit v only.
- Prefix k in {1, 2, 3, 4}: replace the span after each of visits 1 through k.
- Extra depth: at 8 loops, single visit v = 1 and prefix k = 8.

The donor state at visit v comes from the donor's own clean run at visit v with the same seed.

L-Llama4-cut: single visit v in {1, 2, 3} with the input cut after v, plus the onset-matched cut with no state edit. v = 4 has no later visit and is not run.

R-Llama: single layer l in 1 to 16 and prefix through l in 1 to 16, using the donor's state at the same layer exit. R-Llama results are plotted on their own layer axis and are not matched to loop visits.

Readout: greedy next token at the answer position after the full native forward (coda included for L-Llama4). Classify it as original (base gold), counterfactual (donor gold) or other. For L-Llama4 also record the counterfactual-minus-original logit difference after each visit, read through the coda and final norm.

## Predictions

Efficacy is the share of eligible facts whose answer is counterfactual.

- H1, state edits are undone in the re-read model: every L-Llama4 single-visit efficacy is at most 10%, and prefix efficacy first reaches 50% at k = 4. Any violation refutes H1.
- H2, re-reading causes the undoing: L-Llama4-cut efficacy at v = 1 minus the counterfactual rate of the onset-matched cut alone is at least 50 percentage points. A smaller difference refutes H2.
- H3, regular reference (descriptive): R-Llama single-layer efficacy is at least 60% for some l ≤ 4 and at most 20% for every l ≥ 12, the causal-tracing pattern of Meng et al. (2022).
- H4, extra depth (descriptive): at 8 loops, L-Llama4 single-visit v = 1 efficacy is at most its native v = 1 efficacy.

Every comparison reports numerator, denominator and a 95% percentile interval from 10,000 fact-level bootstrap draws with seed 11038. H2 is paired within facts.

## Figures

1. Duration curves: efficacy against visit for single-visit and prefix edits, L-Llama4 and L-Llama4-cut on one panel and R-Llama on its own layer axis.
2. Outcome bars (original, counterfactual, other) per arm at the first-visit or first-layer edit.
3. Per-visit logit difference for the France/Japan pair in L-Llama4, single-visit and prefix edits.
4. A plain-language card generated from summary.json: "We swapped one word inside an AI's head", with measured counts for the regular and recurrent Llama at the earliest edit.

## Code provenance

adapter.py, prepare.py, attention.py and models.json are copied from question-swap at 8db307c8 (main). The only change is that R-Llama loads in FP32. The input cut follows reread-intervention/worker.py at the same commit.
