# Two-hop facts

Do extra loops help a looped model combine two facts it stores, or only recall them?

A two-hop question such as "The capital of the country where the Eiffel Tower stands is" needs two facts. The model must recall France and then use France to recall Paris. For each two-hop question we also asked its two one-hop facts as separate prompts, "The Eiffel Tower is in" and "The capital of France is". If loops add combining steps, two-hop accuracy should rise with loops faster than one-hop accuracy does.

## Method

The items come from three public datasets, sampled once by `prepare.py` into `items.jsonl.gz`.

- **TwoHopFact** (Yang et al. 2024), 1,500 two-hop questions with their two one-hop prompts. Primary dataset.
- **Compositional Celebrities** (Press et al. 2022), 850 two-hop questions with their two one-hop questions. Replication.
- **PopQA** (Mallen et al. 2023), 500 single-fact questions in each third of entity popularity. Recall of stored facts.

Each prompt starts with three complete examples. TwoHopFact prompts get three example sentences such as "The capital of Japan is Tokyo." (`CLOZE_PREFIX` in `prepare.py`). Compositional Celebrities and PopQA prompts get three `Question:/Answer:` pairs (`QA_PREFIX`). An answer counts as correct at a loop count when greedy decoding from the prompt would write one of its aliases in full, checked by teacher forcing in `worker.py`.

Ouro-1.4B and Ouro-2.6B ran at 1, 2, 3, 4, 6 and 8 loops, Huginn-0125 at 4 to 32, and the recurrent Llamas trained at 4 and 32 loops at 1 to 32. A regular Llama and Qwen2.5-1.5B ran once at their native depth. All models ran in FP16 on Kaggle T4s, with revisions pinned in `adapter.py`. Ouro was trained at 4 loops.

An item is eligible for a model when the model gets both one-hop facts right at its trained depth. The preregistered test needs at least 150 eligible items.

There were two runs. The first gave TwoHopFact the dataset's bare cloze prompts. The models continued them with " a" or " the", and no model reached 150 eligible items. The rerun, called thf3, repeated TwoHopFact alone with the 3-shot prefix. The post's TwoHopFact numbers come from thf3. Its Compositional Celebrities and PopQA numbers come from the first run, which already used 3-shot prompts for both.

The predictions were written in [PREREGISTRATION.md](PREREGISTRATION.md) before the first run, and the thf3 section was added before the rerun. `PREREGISTRATION.sha256` holds the hash of the file with both parts. Its links to the design and results notes point into the original working tree and do not resolve here.

## Results

| Prediction | Result |
|---|---|
| H1. On eligible items, two-hop accuracy gains at least 5 points more than one-hop accuracy from 1 loop to the trained depth, with a 95% interval above 0, for both Ouro sizes | Not met. Ouro-2.6B passes on TwoHopFact thf3 at +35.3 points (27.1 to 43.6). Ouro-1.4B has 133 eligible items, below the floor of 150. On Compositional Celebrities both sizes fail, at +6.3 (−1.3 to 14.2) and +1.7 (−5.1 to 8.8) |
| H2. PopQA rare-entity accuracy changes by under 3 points from 1 loop to the trained depth | Supported. +2.0 for Ouro-1.4B and +1.6 for Ouro-2.6B |
| H3. On correct two-hop answers, the bridge entity reaches its best rank at an earlier loop than the answer on more than half the items | Not supported in any Ouro test |
| H4. Recurrent Llama 4 has a smaller compositionality gap than the regular Llama. Exploratory | No advantage. Neither Llama reached the floor |

H1 counts recall as combining. Eligible items are picked because the model recalls both facts at 4 loops, and the test does not check whether it recalls them at 1 loop. A diagnostic written after both runs, and not preregistered, asks how often the model answers the two-hop question when it recalls both facts at the same loop count.

Ouro-2.6B on the 167 eligible TwoHopFact thf3 questions, by loop count.

| Loops | 1 | 2 | 3 | 4 | 6 | 8 |
|---|---:|---:|---:|---:|---:|---:|
| Two-hop accuracy | 19.2% | 45.5% | 65.3% | 73.1% | 69.5% | 65.3% |
| Both facts recalled | 7.2% | 45.5% | 92.8% | 100% | 84.4% | 73.7% |
| Two-hop correct, among questions with both facts recalled at that loop count | 8.3% (12) | 64.0% (86) | 67.1% (167) | 73.1% (167) | 69.5% (151) | 66.9% (145) |

Parentheses give the number of questions with both facts recalled. Most of the gain from 1 loop to 4 is recall. Once both facts are recalled, the two-hop answer rate moves from 64% at 2 loops to 73% at 4. From 2 loops to 4, that rate changed by under 10 points in each of the four tests with enough items.

These rates compare different questions, because more questions have both facts recalled at 4 loops than at 2. On the same questions the two Ouro sizes differ. Ouro-2.6B recalled both facts at 2 and at 4 loops on 76 questions, and its two-hop accuracy on them rose from 49 to 68 correct (64.5% to 89.5%, 19 gained and 0 lost). Ouro-1.4B went from 57 to 56 correct on 75 questions (8 gained, 9 lost). [same_questions.py](same_questions.py), written after both runs, makes these counts from the thf3 rows.

The changes below use the rates on different questions.

| Model | Dataset | Change from 2 to 4 loops (95% interval) |
|---|---|---|
| Ouro-1.4B | TwoHopFact thf3 | −7.2 (−17.8 to 3.5) |
| Ouro-2.6B | TwoHopFact thf3 | +9.1 (−1.4 to 20.3) |
| Ouro-1.4B | Compositional Celebrities | +8.8 (0.4 to 17.2) |
| Ouro-2.6B | Compositional Celebrities | +3.3 (−2.9 to 9.7) |

At 1 loop too few questions have both facts recalled to measure the rate, 12 for Ouro-2.6B and 19 for Ouro-1.4B.

On PopQA, loops raised recall of popular entities. From 1 loop to 4, Ouro-1.4B went from 8.6% to 22.2% (+13.6, 10.6 to 16.8) and Ouro-2.6B from 11.6% to 26.6% (+15.0, 11.8 to 18.2). Rare-entity recall stayed between 6.0% and 8.8% for both Ouro sizes at every loop count, so H2 passes partly because the rare third sits near the floor.

The files behind these numbers are below.

- `results/results-thf3.json`, from `analyze.py` on the thf3 run. TwoHopFact eligibility, accuracy by loop count, H1 and H3. Ouro-2.6B's two-hop accuracy is `ouro26.twohopfact.by_depth.*.two_eligible`
- `results/results.json`, from `analyze.py` on the first run. Compositional Celebrities, PopQA terciles (`*.popqa`) and the bare-prompt TwoHopFact numbers
- `results/two-hop-facts-results-thf3.zip`, the thf3 run as Kaggle packed it: every prompt's result by loop count, logs and the sources that ran
- `results/same-questions.json`, from `same_questions.py` on that archive. Two-hop answers correct at a lower loop count and at the trained one, on the questions with both facts recalled at both
- `results/diagnostics.json`, from `diagnose.py` on both runs. `both_on_eligible` is the share of eligible questions with both facts recalled, `conditional` is the two-hop rate given both facts, `n_both` its count and `conditional_changes` the changes with bootstrap intervals. Keys starting with `two-hop-raw-thf3/` are the rerun and keys starting with `two-hop-raw/` are the first run

## Run

The analysis needs NumPy and does not download a model. It reads the per-prompt files the Kaggle runs wrote. The rerun's files are in this folder.

```sh
unzip results/two-hop-facts-results-thf3.zip 'two-hop-raw-thf3/*' -d raw
python same_questions.py                                         # writes results/same-questions.json
python analyze.py raw/two-hop-raw-thf3 results/results-thf3.json
```

The first run's archive is not included, so these two need a new run of `cell.py`, unpacked into `raw/two-hop-raw/`. Without it, `diagnose.py` drops the first run's entries from `results/diagnostics.json`.

```sh
python analyze.py raw/two-hop-raw results/results.json
python diagnose.py raw/two-hop-raw-thf3 raw/two-hop-raw          # writes results/diagnostics.json
```

The item panel is rebuilt from the pinned dataset files with

```sh
python prepare.py DATA_DIR    # DATA_DIR holds thf.csv, cc.json and popqa.tsv from the URLs in prepare.py
```

`prepare.py` writes `items.jsonl.gz` and `items-manifest.json`. The manifest holds the SHA-256 of each source file and of the panel.

Inference ran inside Kaggle notebooks with two T4 GPUs. [cell-thf3.py](cell-thf3.py) is the notebook cell of the rerun. It embeds a ZIP of `adapter.py`, `items-manifest.json`, `launch.py`, `prepare.py` and `worker.py`, installs `transformers==4.55.0`, then runs `launch.py --variant thf3`. `launch.py` downloads the three datasets, checks that the rebuilt panel matches the manifest, and splits the models across the two GPUs with `worker.py`. [cell.py](cell.py) is the cell of the first run. It embeds an earlier version of `launch.py`, `prepare.py` and `worker.py`, before the thf3 options were added. The scripts here expect `/kaggle/temp` and `/kaggle/working`.

## Data sources and licenses

`items.jsonl.gz` holds prompts and answer aliases sampled from the three datasets below. Each license allows redistribution with attribution, which this section gives.

- **TwoHopFact**, from [google-deepmind/latent-multi-hop-reasoning](https://github.com/google-deepmind/latent-multi-hop-reasoning) at commit `b241cf32`. Yang et al., "Do Large Language Models Latently Perform Multi-Hop Reasoning?" ([arXiv 2402.16837](https://arxiv.org/abs/2402.16837)). The repository licenses its software under Apache 2.0 and its other materials, including the dataset, under CC BY 4.0. `items-manifest.json` and the preregistration list Apache-2.0 for this source, which covers only the code. Changes here are sampling, dropping items whose two-hop prompt names the bridge entity, and adding the 3-shot prefix.
- **Compositional Celebrities**, from [ofirpress/self-ask](https://github.com/ofirpress/self-ask) at commit `559e56ec`. Press et al., "Measuring and Narrowing the Compositionality Gap in Language Models" ([arXiv 2210.03350](https://arxiv.org/abs/2210.03350)). MIT License, copyright 2022 Ofir Press. Changes here are sampling and the `Question:/Answer:` format.
- **PopQA**, downloaded from [akariasai/PopQA](https://huggingface.co/datasets/akariasai/PopQA) on Hugging Face at revision `098765c7`, whose dataset card states no license. The same dataset is published by its authors in [AlexTMallen/adaptive-retrieval](https://github.com/AlexTMallen/adaptive-retrieval) under the MIT License, copyright 2023 Alex Mallen. Mallen et al., "When Not to Trust Language Models" ([arXiv 2212.10511](https://arxiv.org/abs/2212.10511)). Changes here are sampling by popularity third and the `Question:/Answer:` format.

## Limits

The diagnostic was designed after both runs. Its rates compare different questions at different loop counts, because the set of questions with both facts recalled changes with loops. One loop is outside Ouro's trained regime, so the change from 1 loop to 4 also measures general damage at a shallow depth. The rare PopQA third sits near the floor, so H2 has little power. H3 reads token ranks at the last prompt position only. The two runs used different TwoHopFact prompts, and only the thf3 TwoHopFact results meet the 150-item floor. The first run's per-prompt outputs are not included, so `results/results.json` and the first run's entries in `results/diagnostics.json` cannot be regenerated without rerunning inference.
