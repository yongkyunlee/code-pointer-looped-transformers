# Distinct training boards for eight generations of Life

K4c’s looped and regular every-layer models both crossed 95% at 64 boards, the smallest bank it tested. We predict that a data advantage for the looped model at the selected budget will produce a smaller crossing below 64. If the arms cross at the same tested size, the observed regular-to-looped ratio will stay at 1.0. [K4c results](../../../markdowns/recurrent-pretraining/00zzza_life-regular-budget_results_claude.md)

## Fixed training protocol

Run 40 fresh fits on a private Kaggle notebook with two Tesla T4s, one independent worker per GPU. Use the K4c matched training and evaluation code at `93fb4c66bd076ee8cc0cfd0161f0a5f6be19c3c1`. K4c already selected the budget. Train the looped and regular every-layer arms at 4, 8, 16, 32 and 64 distinct boards for each seed (17, 29, 43, 71), including eight new 64-board fits. Report the historical anchor separately. Keep every completed fit regardless of its score.

For each seed, use nested prefixes of the same 16,384-board bank (16 × 16 toroidal boards, density 0.30). Continue K4c’s stream of shuffled permutations of the prefix and draw batches of 16 from that stream. For banks of four and eight, one batch contains four and two complete permutations respectively. Draw the horizon from independently shuffled groups of generations one through eight. Pairs share their common initial weights, boards in order, horizons and learning rates. The looped model receives a target after each shared-block call through its requested horizon. The regular model applies eight separate blocks and receives the target for generation min(block number, requested horizon) at each block.

Use 16,384 successful AdamW updates, cosine decay from 0.002 to 0.0002, weight decay 0.01 and gradient norm clip 1. Keep FP32 weights, FP16 autocast and loss scaling starting at 128. Retry an overflow at the same batch, horizon and rate. A nonfinite loss or eight failed attempts at one update stops the fit. Each fit has 262,144 board presentations on successful updates. The five bank sizes give exactly 65,536, 32,768, 16,384, 8,192 and 4,096 presentations **per board**, respectively. Report retries separately.

## Replay and scoring

Before training, regenerate K4c’s banks and check all original 1,024-update reference schedules, verify train/test disjointness, check exact exposures at the five new sizes, and compare the full 64-board schedules to K4c’s archive. Replay both archived Life-fair seed-17 checkpoints on the 64 fixed test inputs with K4c’s two-thread CPU FP32 evaluator. At generation eight every output cell must match the archive. At generation 32 the exact-board count must match. Preserve stopped-run evidence if a gate fails. The concatenated packed input SHA-256 is `8e72ba803ba25a2b2b305186cbb661be3e0bf3c2c5e7038900618ddae9ffd175`.

Read predictions at generations eight and 32 from one continuous rollout with a live-cell threshold of logit ≥ 0. After eight, reuse the regular model’s eighth block or the looped model’s shared block. An exact board matches the independent synchronous Life oracle at all 256 cells. Record exact boards out of 64 for every fit and endpoint, plus the four-seed totals. The four seeds share the test inputs.

The primary endpoint is the first tested bank size in ascending order with at least 244/256 exact seed-board cases at generation eight. Keep the first crossing if a later score falls. Divide the regular crossing by the looped crossing when both exist. Report an undefined ratio and the observed crossing(s) if either arm misses the cutoff on the entire grid. A crossing at four leaves smaller sizes open. Generation 32 is secondary. Use the fresh anchor in all crossing calculations and describe any difference from K4c. Results are conditional on the budget K4c selected using the same test inputs and seed 17.

## Evidence

Save the frozen source, replay masks, training logs, checkpoints, per-board predictions and runtime in the run archive. Recompute the result from the downloaded masks, verify the checkpoints and matched training streams, and record the archive digest. Plot one point per fit at each generation with horizontal offsets for seed and arm so equal counts remain visible. Report the crossings only for a complete audited grid.
