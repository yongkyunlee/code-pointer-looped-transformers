# P2 · Two-hop facts against one-hop facts by loop count

Written 2026-12-04 before the Kaggle run. Design: [00zzzm](../../../markdowns/recurrent-pretraining/00zzzm_practical-mechanism-tests_design_claude.md), experiment P2. This run combines Stage 0 (gates) and the depth sweep, with the gates applied in the analysis.

## Items

[prepare.py](prepare.py) sampled [items.jsonl.gz](items.jsonl.gz) (SHA-256 in [items-manifest.json](items-manifest.json)) from pinned revisions:

- **TwoHopFact** (Yang et al. 2024, Apache-2.0), commit `b241cf32`. 1,500 items, up to 40 per category, each with its two one-hop cloze prompts and the two-hop cloze prompt, as written in the dataset. Items whose two-hop prompt names the bridge entity were dropped. **Primary.**
- **Compositional Celebrities** (Press et al. 2022, MIT), commit `559e56ec`. 850 items, 50 per category, as 3-shot `Question:/Answer:` prompts. **Replication.** One sampled group (`cc-3339`, the currency symbol of Bosnia and Herzegovina) has no answer alias for its second hop or its two-hop question. The worker skips those two prompts, which leaves 849 scored for each.
- **PopQA** (Mallen et al. 2022), revision `098765c7`. 500 questions per popularity tercile, same 3-shot format. **Storage.**

## Models and depths

FP16 on Kaggle T4s. Ouro-1.4B and 2.6B at 1, 2, 3, 4, 6 and 8 loops. Huginn at 4, 8, 16 and 32 loops. Recurrent Llama 4 and 32 at 1, 2, 4, 8, 16 and 32 loops. Regular Llama and Qwen2.5-1.5B at native depth. Revisions are pinned in [adapter.py](adapter.py).

**Changes from the design.** FP16 for every model, because the recurrent Llama sweep in FP32 would take about four times longer on a T4. Earlier Kaggle sibling runs also used FP16, and every P2 comparison is within this one device. Huginn stops at 32 loops (its native depth) instead of 64 to fit the run in about 1.5 hours.

## Scoring

Prompts are encoded without special tokens. An answer alias is correct at a depth when greedy decoding from the prompt would reproduce the whole alias (` ` + alias), checked by teacher forcing. Aliases shorter than three characters are dropped unless they are the canonical answer. A model passes the run gate when the stepwise readout at native depth gives the native forward's top token on 12 TwoHopFact prompts.

## Hypotheses (TwoHopFact primary, Compositional Celebrities as replication)

- **Eligible items** for a model: both one-hop prompts correct at native depth.
- **Floor gate.** At least 150 eligible items, and at least 10% two-hop accuracy among them at some depth. Models that fail are reported but leave H1.
- **H1, dissociation.** Two-hop accuracy on eligible items at native depth minus at the lowest tested depth, minus the same change in one-hop accuracy over all items (both one-hop prompts, unselected). Prediction: at least +5 points with a 95% bootstrap interval above 0 (resampling items) for both Ouro sizes. Using unselected one-hop items replaces the design's two-template split, which the datasets do not support with a second template for every prompt.
- **H2, storage.** PopQA rare-tercile accuracy at native depth minus the lowest tested depth. Prediction: under 3 points, and smaller than the H1 two-hop change.
- **H3, bridge first.** On two-hop prompts correct at native depth, the loop where the bridge entity's first token has its best rank comes before the loop where the answer's first token has its best rank, on more than half the items. Exploratory for all models except Ouro.
- **H4, siblings.** Compositionality gap at native depth, Recurrent Llama 4 against regular Llama. Exploratory.

The design's format gate (one-hop accuracy at least 50%) is dropped. Teacher-forced alias scoring does not depend on answer format the way free generation does.

## Rerun thf3 · TwoHopFact with a 3-shot cloze prompt

Written 2026-12-05, after the first run and before this rerun. Results of the first run: [00zzzo](../../../markdowns/recurrent-pretraining/00zzzo_two-hop-facts_results_claude.md).

**Why.** The design called for 3-shot prompts on every dataset, but the first run gave TwoHopFact its bare cloze prompts. The models continued them with " a", " the" or " after", one-hop accuracy stayed under 16%, and no model reached 150 eligible items, so the primary test never ran. The first run's TwoHopFact numbers are already known, including Ouro-2.6B's H1 of +22.1 points on 31 eligible items, below the floor.

**Change.** Every TwoHopFact prompt gets the same three complete-sentence demonstrations, `CLOZE_PREFIX` in [prepare.py](prepare.py), followed by the dataset's cloze prompt unchanged. Items, aliases, models, depths, precision, scoring, the readout gate and the floor gate are as in the first run. Only TwoHopFact runs (`launch.py --variant thf3`, [cell-thf3.py](cell-thf3.py)). Compositional Celebrities and PopQA keep their first-run results.

**Hypotheses.** H1, H3 and H4 as written above, on TwoHopFact as the primary dataset. H1 again predicts at least +5 points with a 95% bootstrap interval above 0 for both Ouro sizes. If TwoHopFact fails the floor again, the first run's Compositional Celebrities results stand as the P2 answer.
