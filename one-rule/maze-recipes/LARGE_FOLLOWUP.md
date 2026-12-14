# Larger mazes after the 17×17 results

This descriptive follow-up was specified after the 17×17 results and before evaluating any 33×33 or 65×65 boards. The original pilot qualified zero recipes. Its fallback ranking selected fixed16 for the explorer. The primary result archive and the registered decision are preserved separately.

Across the three seeds on 128 held-out 17×17 mazes, the recipe with supervision at every loop (random_all) averaged 0.795 path F1 at four loops and 0.778 at sixteen. That decline was less than 0.02 in the mean. Seed 1729 fell from 0.803 to 0.735 and then to 0.655 at thirty-two loops. Seed 1730 scored 0.790, 0.789 and 0.779 at those exits. Seed 1731 scored 0.792, 0.809 and 0.813. This observation motivated testing a larger board. The registered pilot rule required retention separately at every seed and at all three deeper exits.

## Boards and comparisons

Evaluate all the following checkpoints without further training or selection. Use seeds 1729, 1730 and 1731 for every comparison.

- **random_all** averages path loss over all training exits at sampled depths of two to eight loops.
- **fixed4** reproduces Experiment A's training. **fixed5** matches the random_all training budget in forward and backward block calls.
- **fixed16** trains with the same number of block calls as **regular32**. **regular8** gives the original regular-depth comparison.

Use the first 32 test boards at 33×33 and the first eight at 65×65. Preserve generator seed zero, the ordered boards and the maze scoring code from the primary run. Report every tied checkpoint at 1, 2, 4, 8, 16 and 32 loops and the regular models at their final layers. Keep per-board masks, confusion counts and changes from four loops. Report exact solves, path F1, per-seed scores and the same 95% t intervals over three paired training seeds used in T1. The intervals condition on these boards. Eight boards at the largest size give limited information about other 65×65 mazes.

The follow-up uses the original 18 checkpoints for these six recipes. Its archive records the full primary archive digest, each selected checkpoint digest, the primary training commit and the separate follow-up commit. Larger-board outcomes have no role in choosing the recipes, exits or explorer checkpoint.
