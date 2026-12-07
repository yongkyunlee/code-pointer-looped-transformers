# Agent episodes

Do extra loops help a looped model act as an agent, and which step of a tool call do they improve?

A model reads a task, picks one tool call, and a simulator runs the call and appends the result. The next call sees that result. The loop count is the only change between runs of the same model, so any difference comes from depth. Four experiments run in this folder.

- **A1.** Two-hop questions from Compositional Celebrities ("What is the calling code of the birthplace of Sofia Boutella?") answered with `search_person`, a second lookup such as `search_country`, and `answer`. 128 question groups, with 0 or 4 distractor records returned beside the true one.
- **A2.** "Book a shipment for order N", where the depot is `h` records away from the order and `m` of those records must be fetched. 14 cells of 64 episodes.
- **A3.** `T` purchase tasks in one episode, where some items are out of stock. 48 episodes per `T`.
- **A4.** Where the depth goes inside a call. Per-loop readouts at branching tokens, and a rule that reads the transcript at 2 loops and decides at 4.

A fifth experiment, A5, gives one forced call over a transcript that already holds every record. It lives in [../agent-derived-calls](../agent-derived-calls/) and imports this folder's simulator and engine.

## Method

[envs.py](envs.py) holds the simulators for A1 to A3. Each episode lists its legal calls, runs the chosen call and returns the result text. [engine.py](engine.py) keeps one KV-cached transcript per loop count and picks a call by greedy decoding restricted to a token trie of the legal calls (`Session.choose`). Formatting cannot fail, so every score measures the choice of tool and argument.

A1 scores single decision points as well as full episodes.

| Point | What the correct call needs |
|---|---|
| D0 | Copy the person's name from the question into `search_person` |
| D1 | Read the bridge value, such as the birth country, from the person record and call the second lookup |
| D2 | The person record already holds the answer, so call `answer` |
| D3 | Read the answer from the second record |
| E | Retry after `search_person` returned "no match" for a misspelled name |
| CF | The person record gives a bridge that contradicts the model's stored knowledge. Follow the record |

Models are Ouro-1.4B and Ouro-2.6B at 1 to 4 loops, Recurrent Llama 4 at 1, 2, 4 and 8, Huginn-0125 at 4 to 32 (A2 only), and the regular Llama sibling and Qwen2.5-1.5B at their single pass. Revisions are pinned in `SPECS` in [engine.py](engine.py). Every model first had to pass `worker.validate`, which checks that chunked, forked and single-feed logits agree with the native forward. All runs used FP16 on two Kaggle T4 GPUs.

Gains compare Ouro at 4 loops with 2 loops. Intervals are 95% paired bootstrap intervals over items or episodes, with 10,000 resamples. Chance comes from a uniform random policy over legal calls with the same seeds ([baselines.py](baselines.py)).

The predictions were written in [PREREGISTRATION.md](PREREGISTRATION.md) before the Kaggle run, and `PREREGISTRATION.sha256` holds its hash. Its link to the design note points into the working repository and does not resolve here. One change from the design is recorded in the preregistration itself. Ranking whole calls by log-probability did not fit a T4, so the policy decodes greedily under the call grammar.

## Results

| Prediction | Result |
|---|---|
| A1a. With 4 distractors, the D1 gain exceeds the D0 gain by at least 5 points, for both Ouro sizes | Supported. D1 gained +58 points [+49, +66] for Ouro-1.4B and +31 [+23, +38] for Ouro-2.6B. D0 was at 100% at 2 loops and gained 0 |
| A1b. The D1 gain is smaller than the closed-book two-hop gain on the same groups | Not supported, in the opposite direction. The closed-book gain was 0 and −2 points |
| A1c. At D2 the share calling `answer` rises, and D1 does not skip its lookup | Supported without distractors only |
| A1d. The share following the counterfactual record rises | Supported. 30% to 84% and 48% to 96% |
| A1e. Episode success grows more than the product of the step gains | Not supported. The steps combine about as independent steps would |
| A2a. For `m` = 0, the first-booking gain grows with `h` | Supported for both Ouro sizes. Not supported for Huginn |
| A2b. 4 loops make fewer redundant lookups, more so as `h − m` grows | Supported for Ouro-1.4B |
| A2c. The regular sibling drops at least 30 points between adjacent `h`, Recurrent Llama 4 less than 15 | Not testable. The regular sibling never exceeded 28% |
| A3a. The success ratio at 4 over 2 loops rises with `T` | Supported. Ouro-2.6B ×1.0, ×1.2, ×3.1 and ×10.5 at `T` = 1, 2, 4, 8 |
| A3b. At equal success, fixed 4 loops ends with a shorter transcript than 2 loops with a written thought | Supported for Ouro-2.6B. 26% to 37% fewer tokens, and higher success |
| A3c. Recovery after a stock-out rises more than per-step accuracy | Not supported |
| A3d. Recurrent Llama 4 at 4 loops beats the regular sibling at `T` = 4 and 8 | Supported at `T` ≤ 4. Both near 0% at `T` = 8 |
| A4-1. Joined arguments and tool names settle at a later loop than copied arguments | Not supported. 74% to 88% of branching tokens had their final pick after loop 1 |
| A4-2. Reading at 2 loops and deciding at 4 keeps at least 95% of fixed-4 success at no more than 60% of the cost | Supported for Ouro-2.6B at `T` = 2. Failed for Ouro-1.4B |

Recurrent Llama 4 made one identical call until the call budget ran out in 742 of 896 A2 episodes at its trained 4 loops, and in 463 at 1 loop. Huginn's first-booking rate over all A2 cells was 8%, 36%, 50% and 47% at 4, 8, 16 and 32 loops, and its gain came from chains of 1 and 2 hops. Huginn ran out of GPU memory in the first run. Its A2 rows come from a rerun started by [../agent-derived-calls/launch.py](../agent-derived-calls/launch.py) with `--rerun`.

### Numbers in the post

| Post claim | Experiment | Where |
|---|---|---|
| Second call through `search_person` with 4 distractor records rises 38% to 95% (Ouro-1.4B) and 69% to 99% (Ouro-2.6B) from 2 to 4 loops | A1, D1, `d` = 4 | `results/summary.json`, `a1.points["ouro14 d=4 D1 @2"]` and `@4`, same for `ouro26`. Gains with intervals in `a1.tests["A1a ouro14"]` |
| Without the extra records, the second call is at 100% at 2 loops | A1, D1, `d` = 0 | `a1.points["ouro14 d=0 D1 @2"]` and `ouro26` |
| Closed-book two-hop accuracy on the same 128 questions changes by 0 and −2 points | P2 closed-book rows | Computed from the per-group rows of the two-hop-facts run, not by a script in this folder |
| Misspelled-name retries rise 9% to 84% and 18% to 100% | A1, E, `d` = 4 | `a1.points["ouro14 d=4 E @2"]` and `@4`, same for `ouro26` |
| Calls that follow a contradicting record rise 30% to 84% and 48% to 96% | A1, CF, `d` = 4 | `a1.points["... d=4 CF @k"]`, also `a1.tests["A1d ouro14 CF d=4"]` |
| Ouro-2.6B gains 46, 42 and 2 points at chains of 3, 4 and 6 hops, chance 25% | A5, chain, hidden arm | `../agent-derived-calls/results/summary.json`, `tests["A5a ouro26"].gain_by_h` |
| A written `Thought:` line raises 6-hop accuracy at 4 loops from 23% to 97% | A5, chain, `h` = 6 | `accuracy["ouro26 chain hidden 6 4"]` and `accuracy["ouro26 chain written 6 4"]` in the same file |
| 8-task purchase episodes succeed in 44% at 4 loops and 4% at 2, and every single-task episode succeeds | A3, Ouro-2.6B | `a3.cells["ouro26 fixed @4 T=8"].success` and `@2`, `T=1` for single tasks. Ratios in `a3.tests["A3a ouro26"]` |
| A free `Thought:` line at 2 loops gives 81% and 62% at 2 and 4 tasks, against 100% and 83% at 4 loops with 26% to 37% shorter transcripts | A3, Ouro-2.6B | `a3.tests["A3b ouro26"]`, fields `success` and `tokens` |
| Recurrent Llama 4 repeats one call until the budget runs out in 742 of 896 episodes at 4 loops and 463 at 1 loop | A2 | Counted from `results/agent-episodes-raw.zip` by [post_numbers.py](post_numbers.py) |
| Huginn's gain stops at 16 loops, mostly from chains of 1 and 2 hops | A2, Huginn | `a2.cells["huginn h=... m=... @d"].first_booking`, averaged by [post_numbers.py](post_numbers.py). Per-`h` gains in `a2.tests["A2a huginn"]` |

[post_numbers.py](post_numbers.py) prints all of these from the saved results, except the closed-book number.

## Files

- [envs.py](envs.py), the A1 to A3 simulators, legal-call lists and scoring
- [engine.py](engine.py), cached fixed-depth sessions and call decoding restricted to the legal calls
- [worker.py](worker.py), runs A1 to A3 for one model at every planned depth and writes JSONL rows
- [launch.py](launch.py), the Kaggle launcher with two GPU queues and a time budget per experiment
- [prepare.py](prepare.py), builds `a1_items.json` from `../two-hop-facts/items.jsonl.gz`
- [baselines.py](baselines.py), the random policy, writes `results/baselines.json`
- [analyze.py](analyze.py), scores the rows against the preregistration, writes `results/summary.json`
- [post_numbers.py](post_numbers.py), prints the numbers quoted in the post
- `a1_items.json`, the 128 A1 groups, their knowledge base and the demonstration
- `results/agent-episodes-raw.zip`, every row from the run (3.6 MB, 48 MB unpacked)
- `results/summary.json` and `results/baselines.json`

## Run

The episodes need a GPU. The analysis runs on a laptop from the saved rows.

```sh
python prepare.py        # writes a1_items.json, needs ../two-hop-facts/items.jsonl.gz
python launch.py         # on a Kaggle notebook with two T4 GPUs, about 6 hours
python worker.py out ouro26 --exps a1,a2,a3 --device cuda:0   # or one model at a time
python baselines.py      # writes results/baselines.json
unzip results/agent-episodes-raw.zip -d /tmp
python analyze.py /tmp/agent-episodes-raw   # writes results/summary.json
python post_numbers.py
```

The workers need `numpy` and the pinned versions the Kaggle run used, `transformers==4.55.0`, `tokenizers==0.21.4`, `huggingface-hub==0.36.0` and `accelerate==1.10.1`. `baselines.py` imports `worker.py`, so it also needs `torch` and `transformers`, but it loads no model. `analyze.py` needs only `numpy`. It downloads the two Ouro tokenizers to split tool names from arguments in A4-1, and without them it skips that split and writes different A4-1 numbers. Every other field matches the saved `summary.json`.

## Limits

The policy picks from legal calls, so the results say nothing about format errors in free generation. Each experiment uses one prompt format and one demonstration. Cells hold 24 to 128 items, so the tests use paired gains and the per-cell intervals are wide. A2 accuracy does not change monotonically with `h` for any model, for a reason we have not found. Recurrent Llama 4 passed the cache validation, and its repeated calls remain unexplained. Huginn ran only A2, with 24 episodes per cell.
