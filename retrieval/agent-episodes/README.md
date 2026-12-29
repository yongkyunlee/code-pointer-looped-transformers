# Agent episodes

Do extra loops help a looped model act as an agent, and which step of a tool call do they improve?

A model reads a question, picks one tool call, and a simulator runs the call and appends the result. The next call sees that result. The loop count is the only change between runs of the same model, so any difference comes from depth.

The experiment, named A1 in the code and data, asks two-hop questions from Compositional Celebrities ("What is the calling code of the birthplace of Sofia Boutella?"). The model answers with `search_person`, a second lookup such as `search_country`, and `answer`. There are 128 question groups, with 0 or 4 distractor records returned beside the true one.

The same Kaggle run also held three other experiments, A2 to A4, which the post does not report. Their code and results are not in this folder. Their predictions remain in the preregistration, and their rows remain in the raw archive.

## Method

[envs.py](envs.py) holds the simulator. Each episode lists its legal calls, runs the chosen call and returns the result text. [engine.py](engine.py) keeps one KV-cached transcript per loop count and picks a call by greedy decoding restricted to a token trie of the legal calls (`Session.choose`). Formatting cannot fail, so every score measures the choice of tool and argument.

The run scores single decision points as well as full episodes.

| Point | What the correct call needs |
|---|---|
| D0 | Copy the person's name from the question into `search_person` |
| D1 | Read the bridge value, such as the birth country, from the person record and call the second lookup |
| D2 | The person record already holds the answer, so call `answer` |
| D3 | Read the answer from the second record |
| E | Retry after `search_person` returned "no match" for a misspelled name. No records are shown, so the scores are the same with 0 and 4 distractors |
| CF | The person record gives a bridge that contradicts the model's stored knowledge. Follow the record |

Models are Ouro-1.4B and Ouro-2.6B at 1 to 4 loops, Recurrent Llama 4 at 1, 2, 4 and 8, and the regular Llama sibling and Qwen2.5-1.5B at their single pass. Revisions are pinned in `SPECS` in [engine.py](engine.py). Every model first had to pass `worker.validate`, which checks that chunked, forked and single-feed logits agree with the native forward. All runs used FP16 on two Kaggle T4 GPUs.

Gains compare Ouro at 4 loops with 2 loops. Intervals are 95% paired bootstrap intervals over items, with 10,000 resamples. Chance comes from a uniform random policy over legal calls with the same seeds ([baselines.py](baselines.py)).

The predictions were written in [PREREGISTRATION.md](PREREGISTRATION.md) before the Kaggle run, and `PREREGISTRATION.sha256` holds its hash. Its link to the design note points into the working repository and does not resolve here. One change from the design is recorded in the preregistration itself. Ranking whole calls by log-probability did not fit a T4, so the policy decodes greedily under the call grammar.

## Results

| Prediction | Result |
|---|---|
| A1a. With 4 distractors, the D1 gain exceeds the D0 gain by at least 5 points, for both Ouro sizes | Supported. D1 gained +58 points [+49, +66] for Ouro-1.4B and +31 [+23, +38] for Ouro-2.6B. D0 was at 100% at 2 loops and gained 0 |
| A1b. The D1 gain is smaller than the closed-book two-hop gain on the same groups | Not supported, in the opposite direction. The closed-book gain was 0 and −2 points |
| A1c. At D2 the share calling `answer` rises, and D1 does not skip its lookup | Supported without distractors only |
| A1d. The share following the counterfactual record rises | Supported. 30% to 84% and 48% to 96% |
| A1e. Episode success grows more than the product of the step gains | Not supported. The steps combine about as independent steps would |

### Numbers in the post

| Post claim | Experiment | Where |
|---|---|---|
| Second call through `search_person` with 4 distractor records rises 38% to 95% (Ouro-1.4B) and 69% to 99% (Ouro-2.6B) from 2 to 4 loops | A1, D1, `d` = 4 | `results/summary.json`, `a1.points["ouro14 d=4 D1 @2"]` and `@4`, same for `ouro26`. Gains with intervals in `a1.tests["A1a ouro14"]` |
| Without the extra records, the second call is at 100% at 2 loops | A1, D1, `d` = 0 | `a1.points["ouro14 d=0 D1 @2"]` and `ouro26` |
| Closed-book two-hop accuracy on the same 128 questions changes by 0 and −2 points | [two-hop-facts](../two-hop-facts/), first run | Computed from the per-group rows of that run, which are not included, and not by a script in this folder |
| Misspelled-name retries rise 9% to 84% and 18% to 100% | A1, E, `d` = 4 | `a1.points["ouro14 d=4 E @2"]` and `@4`, same for `ouro26` |
| Calls that follow a contradicting record rise 30% to 84% and 48% to 96% | A1, CF, `d` = 4 | `a1.points["... d=4 CF @k"]`, also `a1.tests["A1d ouro14 CF d=4"]` |

[post_numbers.py](post_numbers.py) prints all of these from the saved results, except the closed-book number.

## Files

- [envs.py](envs.py), the simulator, legal-call lists and scoring
- [engine.py](engine.py), cached fixed-depth sessions and call decoding restricted to the legal calls
- [worker.py](worker.py), runs one model at every planned depth and writes JSONL rows
- [launch.py](launch.py), the Kaggle launcher with two GPU queues and a time budget per model
- [prepare.py](prepare.py), builds `a1_items.json` from `../two-hop-facts/items.jsonl.gz`
- [baselines.py](baselines.py), the random policy, writes `results/baselines.json`
- [analyze.py](analyze.py), scores the rows against the preregistration, writes `results/summary.json`
- [post_numbers.py](post_numbers.py), prints the numbers quoted in the post
- `a1_items.json`, the 128 A1 groups, their knowledge base and the demonstration. Derived from Compositional Celebrities (MIT License, copyright 2022 Ofir Press), as [two-hop-facts](../two-hop-facts/README.md#data-sources-and-licenses) describes
- `results/agent-episodes-raw.zip`, every row from the run, A2 to A4 included (3.6 MB, 48 MB unpacked). `analyze.py` reads only the A1 rows
- `results/summary.json` and `results/baselines.json`

## Run

The episodes need a GPU. The analysis runs on a laptop from the saved rows.

```sh
python prepare.py        # writes a1_items.json, needs ../two-hop-facts/items.jsonl.gz
python launch.py         # on a Kaggle notebook with two T4 GPUs
python worker.py out ouro26 --device cuda:0   # or one model at a time
python baselines.py      # writes results/baselines.json
unzip results/agent-episodes-raw.zip -d /tmp
python analyze.py /tmp/agent-episodes-raw   # writes results/summary.json
python post_numbers.py
```

The workers need `numpy` and the pinned versions the Kaggle run used, `transformers==4.55.0`, `tokenizers==0.21.4`, `huggingface-hub==0.36.0` and `accelerate==1.10.1`. `baselines.py` needs only Python, and `analyze.py` needs only `numpy`.

## Limits

The policy picks from legal calls, so the results say nothing about format errors in free generation. The experiment uses one prompt format and one demonstration.
