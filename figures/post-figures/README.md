# Post figures

The scripts that draw the post's figures from the saved results in this repo. None of them runs a model.

`primer_figures.py` draws the diagrams and some result charts, and holds the colors, type sizes and helpers that the other scripts import. `figures.py` draws the other result charts. Three figures come from scripts beside their experiments. Everything is written to `out/`, which Git ignores.

## Run

```sh
python primer_figures.py                    # or name single figures: python primer_figures.py booking_task
python figures.py
python ../../trained-range/homing-test/figures.py
python ../../written-steps/loops-vs-cot/figures.py post
```

The scripts need NumPy, Matplotlib and Pillow. Figure 04 also needs both Llama checkpoints in the local Hugging Face cache, so `primer_figures.py` draws it last. The post uses Helvetica Neue and Menlo, and other fonts change the text shapes.

## Figures

| Post figure | Function | Data |
|---|---|---|
| `01_architecture_overview` | `primer_figures.architecture_overview` | none, diagram |
| `02_layers_and_loops` | `primer_figures.layers_and_loops` | none, diagram |
| `03_architecture_detail` | `primer_figures.architecture_detail` | none, diagram |
| `04_stored_vs_compute` | `primer_figures.stored_vs_compute` | safetensors headers of the two Llama siblings |
| `05_weight_values` | `primer_figures.weight_values` | `weight-values/results/summary.json` |
| `06_reread_vs_once` | `primer_figures.reread_vs_once` | none, diagram |
| `07_training_unrolled` | `primer_figures.training_unrolled` | none, diagram |
| `08_training_choices` | `primer_figures.training_choices` | none, diagram |
| `09_booking_task` | `primer_figures.booking_task` | none, one example prompt |
| `10_tool_call_depth` | `primer_figures.tool_call_depth` | `retrieval/booking-calls/results/estimates.csv` |
| `11_retrieval_tests` | `primer_figures.retrieval_tests` | none, diagram |
| `12_two_hop_by_loop` | `primer_figures.two_hop_by_loop` | `retrieval/two-hop-facts/results/diagnostics.json` and the results table in that README |
| `13_tool_result_facts` | `primer_figures.tool_result_facts` | none, one example from `retrieval/agent-episodes/a1_items.json` |
| `14_tool_decision_accuracy` | `primer_figures.agent_result_graphs` | `retrieval/agent-episodes/results/summary.json` |
| `15_answer_depth` | `figures.answer_depth_post` | `trained-range/ouro-depth-sweep/summary.json` |
| `16_nanbeige_depth_limit` | `primer_figures.nanbeige_depth_limit` | `trained-range/nanbeige-passes/results/estimates.csv` |
| `17_regular_passes` | `primer_figures.regular_passes` | none, layer ranges from `trained-range/regular-layer-choice/PREREGISTRATION.md` |
| `18_llama_depth` | `figures.llama_depth_post` | `trained-range/regular-layer-choice/estimates.csv` |
| `19_state_anchor` | `figures.state_anchor_post` | `trained-range/growth-and-break/summary.json` |
| `20_state_swap` | `primer_figures.state_swap` | none, diagram |
| `21_path_independence` | `trained-range/homing-test/figures.py` | `raw/` and `summary.json` in that folder |
| `22_input_interventions` | `primer_figures.input_interventions` | none, diagram |
| `24_tracing_attention` | `primer_figures.tracing_attention` | `one-rule/tracing-inside/summary.json` |
| `25_moe_layer` | `primer_figures.moe_layer` | none, diagram |
| `26_moe_in_loop` | `primer_figures.moe_in_loop` | none, diagram |
| `27_expert_change` | `figures.expert_change_post` | `experts/moeut-routes/summary.json` |
| `29_expert_cache` | `figures.expert_cache_post` | `e2-*.json` and `e3-regular.json` in `experts/moeut-router-signals/` |
| `30_written_steps_setup` to `33_hidden_step_probes` | `written-steps/loops-vs-cot/figures.py` | `summary.json` and `surface_baseline.json` in that folder |

The post has no figures 23, 28 and 33. Figure 33 was dropped because its prompt-only baseline was too weak, as the README of `written-steps/loops-vs-cot` explains.
