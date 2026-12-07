# A5 · Derived call arguments by loop count

Written 2026-12-05 before the Kaggle run. Follows A1-A4 ([agent-episodes](../agent-episodes/PREREGISTRATION.md)), which was running on Kaggle when this was written, with no A1-A4 results available.

## Why

In A1 the tool to call is fixed by the demo, and every argument is copied from the task or a search result. A loop adds serial computation at a token, so the test needs calls whose argument takes hidden computation over results already in the transcript. It should vary that amount while the tool, the format and the candidate set stay fixed.

## Items

Each item is one forced call after `Call:`. The legal calls are listed, and the model picks one by greedy decoding restricted to their token trie (`Session.choose` in [engine.py](../agent-episodes/engine.py)). Scoring is exact match.

- **chain.** A2 lookup chains ([envs.py](../agent-episodes/envs.py)) with every record known (`m` = 0): four chains, records shuffled. The legal calls are `book_shipment(order, depot)` for the target order and each of the four depots in view, so chance is 25%. The depot is `h` ∈ {1, 2, 3, 4, 6} hops from the order. Each `h` has 128 seeds, `10000·h + k`. Seeds with `k` < 64 are the same episodes as A2's free arm, which can also fetch records.
- **ops.** A purchase task. The transcript holds `search_offers` results (5 offers with seller, price, stock) and `list_sellers` results (5 sellers in 2 regions), followed by `buy(offer_id)`, so chance is 20%. The transcript is identical across `k` except for the task sentence. There are 160 seeds (`70000 + i`), each shown with all four tasks.
  - `k` = 0: the offer from a named seller (one lookup).
  - `k` = 1: the cheapest offer.
  - `k` = 2: the cheapest offer in stock.
  - `k` = 3: the cheapest in-stock offer from a seller in a named region (joins the two results).

  Answers differ across `k`, and each lower `k`'s answer is a lure: the answer obtained by dropping one constraint.

**Arms.** *Hidden*: as above. *Written*: a `Thought:` line before `Call:` states every intermediate except the last operation.
- chain: the chain IDs up to the last record, which leaves one hop.
- ops: the qualifying offers with their prices, which leaves the minimum.

The demonstrations match the arm: one chain example, and four ops examples, one per `k`.

## Models and depths

Ouro-1.4B and Ouro-2.6B at 1, 2, 3, 4 loops. Recurrent Llama 4 at 1, 2, 4, 8. The regular Llama sibling and Qwen2.5-1.5B at native depth. FP16 on two T4s. Each model must first pass the A1-A4 `validate` gate. Ouro depth-4 runs record the restricted argmax after every loop at branching tokens.

## Hypotheses

Gains are Ouro at 4 loops minus 2 loops. Intervals are 95% paired bootstrap over items, with 10,000 resamples.

| ID | Measure | Supports the loop claim if |
|---|---|---|
| A5a | chain, hidden: gain by `h` | Slope over `h` positive, interval above 0, both Ouro sizes |
| A5b | ops, hidden: gain at `k` = 3 minus gain at `k` = 1 | ≥ +5 points, interval above 0, both sizes |
| A5c | Hidden-arm gain minus written-arm gain, at `h` ≥ 3 and at `k` ≥ 2 | Positive: depth substitutes for writing the intermediates |
| A5d | Share of errors that pick the lure for one dropped constraint (ops) | Falls from 2 to 4 loops |
| A5e | Settle loop of the argument's branching tokens, depth-4 Ouro, by `h` and `k` | Rises with `h` and `k` |
| A5f | chain, `k` < 64: forced-arm accuracy against A2 free-arm first-booking accuracy, same episodes | Reported, no direction predicted |
| A5g | Recurrent Llama 4 at 4 and 8 against the regular sibling, hidden arm | Recurrent ahead at the largest `h` and `k` |

**Expected from earlier results.** P2 found that combining two recalled facts gains little from 2 to 4 loops. Trained loops in P1 ran one hop per loop. My expectation is a gain of a few points at `h` ≤ 2 that shrinks at larger `h`, because Ouro was not trained for chains. The written arm should be near ceiling at every depth. That outcome fails A5a and A5b.

**Shortcut baseline.** Uniform choice over legal calls: 25% for chain, 20% for ops.
