# A1-A4 · Agent episodes by loop count

Written 2026-12-05 before the Kaggle run. Design: [00zzzp](../../../markdowns/recurrent-pretraining/00zzzp_agent-loop-experiments_design_claude.md).

## Policy and scoring

Every step, the model picks one call from the legal calls the environment lists ([envs.py](envs.py)). The pick is greedy decoding restricted to a token trie of those calls ([engine.py](engine.py), `Session.choose`). The simulator executes the call and appends `Result: ...`. Each depth runs its own KV-cached episode. The header and demonstration are cached once per depth and shared.

**Change from the design.** The design ranked whole calls by summed log-probability. Copying a cache once per candidate does not fit a T4 at these transcript lengths, so the policy decodes greedily under the call grammar. Formatting still cannot fail.

**Readouts on Ouro.** For depth-4 Ouro runs, every branching token records the restricted argmax after each of loops 1 to 4, plus the exit gate. These are exact for a depth-k session on the same transcript. A4 Part 1 uses them.

## Models and depths

| Model | A1 | A2 | A3 |
|---|---|---|---|
| Ouro-1.4B, Ouro-2.6B | 1, 2, 3, 4 | 1, 2, 3, 4 | 2, 3, 4; thinking at 2 (T ≤ 4); rule 2/4 (T = 2, 4) |
| Recurrent Llama 4 | 1, 2, 4, 8 | 1, 2, 4, 8 | 2, 4 |
| Huginn-0125 | 8, 32 (64 groups) | 4, 8, 16, 32 (24 per cell) | not run |
| Regular Llama sibling, Qwen2.5-1.5B | native | native | native |

FP16 on two T4s. Each model must pass `worker.validate` first: chunked, forked and single-feed logits at native depth agree with the native forward within 2% relative L2 (5% for Recurrent Llama 4, 10% for Huginn), with the same top token. Huginn matched to 2e-6 in FP32 on the Mac and drifted 7% in FP16 over 32 loops.

## Sizes

- **A1.** 128 Compositional Celebrities groups (8 per category, 16 categories, seed 20261205) × distractors `d` ∈ {0, 4}. Each gives decision points D0, D1, D2, D3, E and CF, plus one episode of at most 4 calls.
- **A2.** 14 cells (`h` = 1 with `m` ∈ {0, 1}; `h` ∈ {2, 3, 4, 6} with `m` ∈ {0, 1, 2}), 64 episodes per cell. The call budget is `h + 3`.
- **A3.** `T` ∈ {1, 2, 4, 8}, 48 episodes per `T`. The call budget is `4T + 4`.

Each experiment has a reserved time budget ([launch.py](launch.py)). Items run in the outer loop and depths in the inner loop, so a stopped run still gives paired data across depths.

## Hypotheses

Gains compare Ouro at 4 loops with 2 loops unless stated. Intervals are 95% paired bootstrap intervals over items (A1) or episodes (A2, A3), with 10,000 resamples.

| ID | Measure | Supports the claim if |
|---|---|---|
| A1a | Gain at D1 minus gain at D0, `d` = 4 | ≥ +5 points, interval above 0, both Ouro sizes |
| A1b | D1 gain against P2's closed-book two-hop gain on the same groups | D1 gain smaller |
| A1c | D2 share choosing `answer`; D1 share skipping to `answer` | D2 rises, D1 skipping does not |
| A1d | CF share following the record | Rises |
| A1e | Episode success ratio against the product of D0, D1 and D3 ratios | Larger |
| A2a | For `m` = 0, first-booking accuracy gain by `h` | Gain grows with `h`: positive slope, interval above 0 |
| A2b | Redundant lookups per episode, 4 minus 2 loops, against `h − m` | Negative, and more negative as `h − m` grows |
| A2c | Regular sibling against Recurrent Llama 4 at 8 passes, `m` = 0 | Regular drops ≥ 30 points between adjacent `h`, recurrent < 15 |
| A3a | Episode success ratio 4/2 by `T` | Rises with `T` |
| A3b | Final transcript tokens at equal success, thinking at 2 against fixed 4 | Fixed 4 shorter |
| A3c | Next-call recovery after an error, 2 to 4 loops | Rises more than per-step accuracy |
| A3d | Recurrent Llama 4 at 4 against regular, `T` = 4 and 8 | Recurrent higher |
| A4-1 | Settle loop at branching tokens by role: tool name, copied argument, joined argument | Joined arguments and tool names settle later than copied arguments |
| A4-2 | Rule arm (reading at 2 loops with KV copied upward, decision tokens at 4) against fixed 4 and 2 | ≥ 95% of fixed-4 success at ≤ 60% of its block cost |

**Argument roles for A4-1.**

- *Copied:* A1 D0 and E, A2 `get_order`.
- *Joined:* A1 D1 and D3, A2 `book_shipment` with `h − m` ≥ 1 known links.
- *Other:* everything else.

**Shortcut policies.** Uniform random over legal calls in each simulator, run locally with the same seeds.

## Dropped from the design

- A2d, intermediate IDs in hop order: needs per-candidate scoring.
- Huginn `continuous_compute`, and Huginn in A3: cost.
- The gate replay in A4 Part 2: per-token exit inside chunked prefill is not supported by the cached forward.
