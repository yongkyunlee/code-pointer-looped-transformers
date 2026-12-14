# T1 · Maze training depth

Registered before submitting the notebook. Experiment A at `7decdbc685f366453c4ad3665472a4d3ae08d4b9` supplies the board generator, Transformer, optimizer recipe and old raw predictions. All weights in T1 start from scratch. The notebook builder takes a full Git commit and reads the registered sources from that revision. Every final checkpoint records its source commit, recipe and seed. SHA-256 identifies the individual weight files.

## Question and comparisons

Does changing the exit used for training preserve path cells when the same block runs past the trained depth? Experiment A measured a mean 17×17 path F1 of 0.803 after four loops and 0.596 after sixteen. Zhou et al. found that the choice of supervised exit affected answer retention on state-machine execution. Bansal et al. studied progressive supervision and input recall in recurrent maze solvers. T1 tests the recipe on Experiment A's Transformer and measures the reach of a fixed frontier decoder. [T1 and prior work](../../../markdowns/recurrent-pretraining/00v_loop_viral_experiments_v2_claude.html#train-depth)

Each loop executes two width-48 blocks. Use the original initialization, input recall, 9×9 stream, batch size 32, weighted binary cross-entropy, gradient clipping, FP16 gradient scaling and 3,600-step AdamW cosine schedule. Seeds 1729, 1730 and 1731 train every arm on identical ordered examples within seed. Preserve hashes of inputs and labels, block initialization, per-update depths, optimizer steps actually taken and all 27 final checkpoints. Check the input-stream hashes against A. Count a block call per batch forward or backward separately. The additional head calls and the optimizer costs differ across some arms.

| Recipe | Training loops or layers | Supervised exits | Backpropagation |
|---|---|---|---|
| fixed4 | 4 loops | Final | Full |
| random_last | 2–8 loops | Final | Full |
| random_all | Same 2–8 schedule | Average the path loss after every loop | Full |
| random_trunc | 2–16 loops | Final | Last four loops, or all if fewer |
| fixed5 | 5 loops | Final | Full |
| fixed9 | 9 loops | Final | Full |
| fixed16 | 16 loops | Final | Full |
| regular8 | 8 distinct layers | Final | Full |
| regular32 | 32 distinct layers | Final | Full |

Shuffle nearly equal depth counts independently of the maze stream. Make the mean exactly five or nine loops as appropriate. fixed5 matches the block budget of random_last and random_all in both directions. fixed9 matches the forward budget of random_trunc. Truncation and its wider depth range change together. fixed16 and regular32 see the same examples, width, initial corresponding block weights and number of forward and backward block calls. Report unique parameters separately.

Fit fixed4 first and compare with the archived fixed4 results for the same seeds. Reproduction means the training-stream hashes match, the mean F1 at four and sixteen loops each differs from A by at most 0.03, and the pooled change is negative. Report the per-seed differences, even if the mean agrees. If the numerical criterion fails, retain the new fixed4 as the within-run control and describe the replication failure. Do not restart a valid fit to improve its score.

## Test and extension

Read the tied output at 1, 2, 4, 8, 16 and 32 loops. Evaluate regular8 and regular32 at their native final layers. Across all seeds, use A's same 128 test mazes per size at 9×9 and 17×17. Fit and select nothing on those paths. Raw counts and packed truth and prediction masks support exact solves, per-board F1, missing and extra cells, and which correct and incorrect cells disappear or appear beyond four loops.

Use separate 17×17 pilot mazes, indices 0–63 from A's pilot split, shared by all seeds. A tied recipe qualifies for extension if its mean four-loop pilot F1 over seeds is at least 0.75 and every seed's pilot F1 at eight, sixteen and thirty-two loops stays within 0.02 below its own four-loop score or improves. Among qualifying recipes choose the highest across-seed mean 32-loop pilot F1, then the highest sixteen-loop F1, then the first recipe in lexical order. If none qualifies, use the same ordering over all tied recipes for export. Preserve that selection regardless of test performance. Export seed 1729 with regular8 as the explorer's regular comparator.

If any recipe qualifies, measure every qualifier plus fixed4, regular8 and regular32 on the same 32 held-out 33×33 boards and eight 65×65 boards from each size's test split. Run all three seeds at every selected size. Report the board counts alongside the large-board measurements.

## Endpoints and uncertainty

The primary contrast is the change in mean per-maze 17×17 test F1 from four to sixteen loops, paired by board and seed. Compare the change for each random arm with fixed4 and its compute control. Report eight- and thirty-two-loop scores to expose later decline. Compare fixed16 against regular32 at 32 executed blocks using exact solves and F1. Check the 9×9 native results for failure to learn the training task. Report seed-level values and the mean with a two-sided Student t interval across the three paired training seeds (2 degrees of freedom). These intervals condition on the shared test boards. The comparisons are descriptive and have no multiplicity correction.

Hold the 17×17 frontier probe fixed across depth. Fit A's class-balanced ridge reader on ordinary floor cells from 24 probe-fit boards at block eight, using whether the shortest distance from the start is at most eight moves. On 24 disjoint probe-test boards, compare the fraction called reached after eight and thirty-two blocks for distances 9–32, subtracting the change beyond distance 32. Require the paired 95% interval for this difference to clear zero, block-eight mean balanced accuracy of at least 0.60, and a decrease of at most 0.05 in mean hits within eight moves to call the measurement consistent with advancing reach. Train a second frozen reader for the fixed four-move label and refit the moving-radius reader by depth as controls. Report inconclusive or saturated readers and the absence of a block-32 measurement for regular8. A stable F1 and a moving frontier are separate outcomes.

The depth-dial thesis predicts that training can preserve or improve path F1 as inference depth increases. A benefit over the paired fixed control would support a recipe effect in this setting. Loss of path cells in all arms or a stable path with little evidence of additional reach would limit the practical benefit of adding depth. Record exact solves even when F1 moves in the opposite direction.
