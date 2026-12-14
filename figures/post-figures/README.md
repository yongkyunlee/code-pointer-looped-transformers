# Post figures

Which script draws each figure in the post, and from which saved results?

These scripts redraw post figures from saved results and diagrams. None of them reruns a model. `figures.py` writes eight figures into this folder and three post figures directly. `crop_headers.py` copies experiment figures into the post without their drawn title band. `primer_figures.py` draws the primer diagrams, the "five whys" ladders and phone-width redraws of some experiment charts. `life_gif.py` and `life_attention_gif.py` draw the two animated Life figures.

The scripts use the original working-tree paths. Data folders are read as `experiments/loop-transformer/<name>/` (the parent of this folder), and post figures are written to `posts/2026/images/40_loop_transformers/` two levels above that. In this repo the data folders sit in group folders such as `trained-range/` and `life/`, so `ROOT` and `OUT` in each script must be pointed at them before a rerun.

## Post figures written here

| Post figure | Script | Data in this repo |
|---|---|---|
| `01_architecture_overview.png`, `02_layers_and_loops.png`, `04_architecture_detail.png`, `07_reread_vs_once.png`, `08_training_unrolled.png`, `09_training_choices.png`, `37_moe_in_loop.png`, `47_retrieval_tests.png`, `48_booking_task.png`, `49_tool_result_facts.png`, `50_chains_and_episodes.png`, `55_llm_vs_life.png` | `primer_figures.py` | none, diagrams |
| `05_stored_vs_compute.png` | `primer_figures.py` | safetensors headers of the two Llama siblings in the local Hugging Face cache |
| `15_state_split.png`, `54_hidden_states.png` | `primer_figures.py state_split hidden_states` | `life/life-layer-rules/state-split.json` |
| `27_rule110.png` | `primer_figures.py` | `one-rule/dynamics-classes/raw/`, extracted from its results ZIP |
| `28_life_layer_rules.png` | `primer_figures.py` | `life/life-layer-rules/summary.json` |
| `30_life_small_banks.png` | `primer_figures.py` | `life/life-small-banks/summary.json` |
| `34_tool_call_depth.png` | `primer_figures.py` | `retrieval/booking-calls/results/estimates.csv` |
| `36_two_hop_by_loop.png` | `primer_figures.py` | `retrieval/two-hop-facts/results/diagnostics.json` |
| `51_tool_decision_accuracy.png`, `52_chain_episode_accuracy.png` | `primer_figures.py` | `retrieval/agent-episodes/results/summary.json`, `retrieval/agent-derived-calls/results/summary.json` |
| `60_regular_passes.png` | `primer_figures.py regular_passes` | layer ranges from `trained-range/regular-layer-choice/PREREGISTRATION.md` |
| `18_answer_depth.png` | `figures.py` | `trained-range/ouro-depth-sweep/summary.json` |
| `20_state_anchor.png` | `figures.py` | `trained-range/growth-and-break/summary.json`, `trained-range/question-swap/summary.json` |
| `59_llama_depth.png` | `figures.py` | `trained-range/regular-layer-choice/estimates.csv` |
| `40_moe_freeze.png` | `figures.py`, then `crop_headers.py` | `experts/moeut-routes/summary.json` |
| `19_nanbeige_depth_limit.png`, `24_reread_growth.png`, `26_life_fair.gif`, `32_tracing_attention.png` | `crop_headers.py` | the figures in `trained-range/nanbeige-passes/results/`, `trained-range/reread-intervention/`, `life/life-fair/`, `one-rule/tracing-inside/` |
| `58_life_attention_math.gif` | `life_attention_gif.py` | `life/life-loop/life-loop-results.zip` and `life/life-loop/train.py` |

The scripts also write images that the current post does not show: `10`, `11`, `12`, `16`, `17`, `22`, `25`, `29`, `33`, `35`, `38` and `56` from `primer_figures.py`, `13`, `14`, `23`, `31` and `39` from `crop_headers.py`, and `57` from `life_gif.py`. `figures.py` also writes `state-anchor.png`, `question-swap.png`, `rule110.png`, `life-budget.png`, `moe-settle.png`, `moe-freeze.png`, `life-small-banks.png` and `answer-depth.png` into this folder; they are kept here. Post figure `21` is drawn by `figures.py` in [trained-range/homing-test](../../trained-range/homing-test). Post figures `06` and `41` to `46` are copies of figures in [weight-values](../../weight-values), [experts](../../experts) and [written-steps/loops-vs-cot](../../written-steps/loops-vs-cot). Figure `53` is not drawn by any script in this repo.

## Run

```sh
python primer_figures.py
python primer_figures.py state_split hidden_states regular_passes
python figures.py
python crop_headers.py
python life_gif.py
python life_attention_gif.py
```

With no arguments `primer_figures.py` draws everything except `state_split`, `hidden_states` and `regular_passes`, which run by name. The scripts need NumPy, Matplotlib and Pillow, and `life_attention_gif.py` also needs PyTorch.

`12_completion_panel.png` reads [trained-range/sibling-completions](../../trained-range/sibling-completions) and `life-budget.png` reads [life/life-regular-budget](../../life/life-regular-budget). One input is not in this repo: `31_life_seed_analysis.png` reads `life-seed-analysis`, which is not published. `rule110.png` and `27_rule110.png` need `one-rule/dynamics-classes/raw/`, whose results ZIP is not included because of its size. `question-swap.png` and `23_question_swap.png` need `raw/llama4/` extracted from `trained-range/question-swap/question-swap-results.zip`. `primer_figures.py` reads `diagnostics.json` and the two agent `summary.json` files at the top of their folders, where they sat in the original tree. Here they are under each folder's `results/`.
