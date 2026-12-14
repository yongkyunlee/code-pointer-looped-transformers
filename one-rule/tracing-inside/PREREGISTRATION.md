# Inside the P1 tracing models

Written 2026-12-05 before any of these analyses ran. Task, models and training are P1 Stage A ([practical-tracing](../practical-tracing/PREREGISTRATION.md), [tracing.py](../practical-tracing/tracing.py)). The Kaggle run kept scores but no weights, so [train.py](train.py) refits eight models on the Mac CPU with the same code and saves them: both arms, seeds 17 and 29, banks of 16,384 and 262,144 programs. Exploratory: no result here gates another run.

## The claim

One loop does one hop. On loop `k`, the query position finds the line whose left side is the node it reached after `k − 1` hops and copies that line's right side.

Two other algorithms also fit the per-loop readout targets, so the readout alone cannot tell them apart:

- **Lines advance in parallel.** Every line's own state moves one hop down its chain per loop, and the query keeps reading its own first line.
- **Pointer doubling.** Every line's state jumps twice as far each loop (1, 2, 4, 8 hops), so a chain of 8 resolves in about 3 loops.

## Views and predictions (looped arm, both banks)

1. **Attention.** On test programs of 8 hops, the attention from the query position at loop `k` (best head) onto the line for hop `k`. One hop per loop predicts at least 50% on that line at every loop from 1 to 8, a staircase along the chain. Parallel lines or doubling predict weight staying on the queried variable's own line.
2. **Line states.** A linear probe, trained on separate programs, decodes from each line's state after loop `k` the node `d` hops down its chain, for `d` from 1 to 8. One hop per loop predicts lines keep `d = 1` and gain nothing further. Parallel lines predict `d = k + 1`. Doubling predicts `d = 2^k`.
3. **Line patching.** In an 8-hop program, edit the line for hop `j` so it points into another chain at the same depth. Copy only that line's state from the edited run into the original run after loop `t`. One hop per loop predicts the answer follows the edit when `t < j` and ignores it when `t ≥ j`.
4. **Past training.** Readout after each of 16 loops on programs of 9 to 16 hops. Reported descriptively: the loop where the readout first leaves the chain, and where wrong answers come from (same chain, another chain, or a digit).

The regular arm gets views 1 and 4 by layer, to locate where it loses the chain.
