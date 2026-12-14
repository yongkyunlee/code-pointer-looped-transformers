# P1 Stage A · Variable tracing with a target after every hop

Written 2026-12-04 before the Kaggle run. Design: [00zzzm](../../../markdowns/recurrent-pretraining/00zzzm_practical-mechanism-tests_design_claude.md), experiment P1 Stage A.

## Task and models

[tracing.py](tracing.py) defines everything. A program has four chains of `h` assignment lines (`x_h = x_{h-1}`, ..., `x_1 = digit`) over 64 variable names and 10 digits, with distinct names and digits per program. One input position holds one line, embedded as `E_lhs(lhs) + E_rhs(rhs)`. There is no positional encoding, so line order carries no information. The query position holds the queried name. The answer is the digit at the end of the queried chain.

- **Looped arm.** One shared Transformer layer (width 64, 4 heads, MLP 256), 67,978 weights.
- **Regular arm.** Eight distinct layers of the same shape, 418,762 weights.
- Both arms run 8 steps in training with a shared readout after each step. The target after step `k` is the name reached after `k` hops, or the digit once the chain ends. Past step 8 the regular arm repeats its last layer.

## Training and test

Seeds 17, 29, 43 and 71. Training banks of 8,192, 16,384, 32,768, 65,536, 131,072 and 262,144 distinct programs, split evenly over hops 1 to 8. Smaller banks are prefixes of the largest. 8,192 AdamW updates of 32 programs, all with one hop count per batch, with cosine decay from 0.002 to 0.0002, weight decay 0.01, gradient clip 1. Test: 256 fresh programs per hop for hops 1 to 16. Hops 1 to 8 are read after 8 steps, hops 9 to 16 after 16 steps.

**Change from the design.** The design listed banks of 16 to 4,096 programs. A CPU pilot on seed 17 found that neither arm learned hop 8 at 1,024 or 4,096 programs (looped 65/256 and 49/256, regular 51/256 and 32/256), and the looped arm reached 255/256 at 65,536 while the regular arm scored 62/256. The grid moved up to bracket the crossing. The pilot used the same code and is not part of the result.

## Measures

- **A1, data.** For each arm, the first bank size where the four seeds together reach at least 95% exact at hop 8 (973 of 1,024). Ratio = regular crossing / looped crossing. The mechanism predicts a ratio of at least 4. If the regular arm never crosses, report the ratio as greater than the largest bank divided by the looped crossing.
- **A2, length.** Exact at hop 16. The mechanism predicts the looped arm keeps at least half its hop-8 score and the regular arm falls below 20%. The pilot suggests A2 will fail for both arms (looped 39/256 at hop 16 on the largest bank).
- **Gate to Stage B.** Stage B (LoRA on the Llama siblings) runs only if A1's ratio is at least 4.

Chance at the final answer is about 1 in 4, because the answer is one of the four digits in the program.
