# Stopping rule, scored after the space

Written on 2026-12-29, before the rerun and after seeing the results of [stopping-rule](../stopping-rule/).

## Reason

The first run scored the ten digits right after `Answer:`. No model's top token was a digit there, on any of the 240 test questions at any exit. The Llamas' final top token was a space on every question, and Ouro's on at least 235 of 240. The scores therefore compared digits at a position where the model was about to write something else.

## Change

Every prompt gets one space after `Answer:`. Nothing else in the prompts changes. `worker.py` is the file of the first run, byte for byte, with the same checkpoints, revisions, exits, seeds, FP16 setting and native checks. The questions, answers and the calibration and test split are the same. The rules, threshold grids, block counts and bootstrap come from the first run's `audit.py`.

Huginn is left out. Its tokenizer joins the space and the digit into one token, so this prompt would score a position it does not use. The other four models run: Ouro-1.4B, Recurrent Llama 4, Recurrent Llama 8 and the regular Llama.

## Format check

At the deepest exit, the unrestricted top token must be one of the ten digits on at least 90% of the test questions. If a model fails, its accuracy still does not measure what it would write, and no claim is made from it.

Addition has a second risk. A model may start writing the whole sum instead of its last digit. For addition questions whose sum starts and ends with different digits, report how often the chosen digit is the sum's first digit. If that share is above one third at a model's deepest exit, its addition scores are set aside and its claims rest on the 120 lookup questions. In the first run Ouro chose the first digit on 60 of 105 such questions, mostly because it chose 1 almost everywhere.

## Comparisons

1. **Primary.** For Ouro-1.4B and Recurrent Llama 4, each adaptive rule's accuracy minus the accuracy of the fixed exit chosen on the calibration questions, with the paired 95% interval. The statement "no early-stopping rule was more accurate than a fixed loop count" stands for a model if no adaptive rule has an interval entirely above 0.
2. **Descriptive.** The same rules against the most accurate fixed exit on the test questions. That exit is chosen with the test answers, so it favors the fixed exit.
3. Layer passes for every rule, and results by task and seed.

Expected: accuracy above the first run's 13% to 21%, mostly on lookup. No prediction is made for the primary comparison. On the first run's scores, it favored Ouro's exit gate by 5.4 points (2.5 to 8.3) over the 2 loops chosen on calibration, and no other rule had an interval entirely above 0. The gate was one question behind the best fixed exit on the test questions, 3 loops.

All results are reported, whichever way they point. The first run's files stay as they are.
