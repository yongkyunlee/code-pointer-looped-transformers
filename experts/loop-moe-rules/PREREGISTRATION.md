# Rule tables in expert choices, and router designs past the trained depth (E5, E6)

Frozen 5 December 2026, before training. One Kaggle notebook (GPU T4 ×2) trains every model from scratch.

## Tasks

Both tasks repeat one local rule, one application per loop, with a target after every loop.

- **Life.** 16×16 torus boards, 30% live cells. Loop t must output generation t. Trained at 8 loops. Each cell attends to its 8 neighbors.
- **Addition.** Two n-bit numbers, least significant bit first, one token per position (the bit pair), plus one zero position for the carry out. After loop t the target is the sum with carries propagated t positions: c⁽⁰⁾ = 0, c_i⁽ᵗ⁾ = g_{i−1} ∨ (p_{i−1} ∧ c_{i−1}⁽ᵗ⁻¹⁾), output p_i ⊕ c_i⁽ᵗ⁾, where g is AND and p is XOR of the bit pair. Trained on 12-bit numbers at 13 loops. Each position attends to itself and its lower neighbor.

## Model

Width 64, 4 heads, two blocks per loop with pre-norm local attention and a feed-forward layer, a LayerNorm on the state after each loop and a per-cell output head. MoE layers have 16 experts of hidden size 64 and route each token to 2 (softmax router, renormalized top-2 weights, switch balance loss at 0.01). The dense arm uses hidden size 128, the same active feed-forward weights. AdamW, learning rate 1e-3 with cosine decay to 1e-4, weight decay 0.01, gradient clip 1, 4,000 steps for Life and 3,000 for addition, batch 64 boards or 128 sums, mean binary cross-entropy over all loops. Four seeds (1, 2, 3, 4) per task and arm.

## Arms (E6)

- **dense:** no experts.
- **shared:** one router per block, shared across loops.
- **per-loop:** a separate router per block and loop; past the trained depth the last trained router is reused.
- **loop-index:** the shared router also receives a fixed sinusoidal encoding of the loop number.
- **input:** the shared router also receives the token's input embedding on every loop. The state itself does not.

## Measures

**E6 depth.** Life: share of 512 held-out boards exactly right at each generation from 1 to 64. Addition: share of 512 held-out sums exactly right at 12, 24, 48, 96 and 192 bits, run for n + 1 loops. Report mean and range over seeds.

**E5 rule table.** For the shared-router models, run 64 boards or 128 sums through the trained loops and record each token's top-1 expert in each block. The rule case is (alive, live-neighbor count) of the cell in the previous generation for Life (18 cases), and (type of the lower position among none, 0+0, mixed, 1+1; carry into the lower position before this loop; own XOR bit) for addition (16 cases). Report the normalized mutual information of expert with rule case and of expert with loop number, per block, mean over seeds. Show the rule case × expert heatmap of the block with the higher rule-case NMI for seed 1.

## Predictions

E5: on both tasks, expert choice carries more information about the rule case than about the loop number (rule-case NMI above loop NMI in the block that reads the neighborhood). This would be the opposite of MoEUT on text, where the expert set mainly records the visit.

E6: loop-index routers extrapolate worst, because the router sees loop numbers it never trained on. Shared and input routers stay closest to dense. Per-loop routers fall between.

A CPU check before the run (one seed, 800 steps) found the shared and dense addition models exact up to 48 bits, so the addition range was widened to 192 bits and Life to 64 generations before the Kaggle run.

## Gate

A model counts for E5 only if it reaches at least 95% exact accuracy at the trained depth. Report every model's in-distribution accuracy, including failures.
