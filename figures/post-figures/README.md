# Post figures

Which script draws each figure in the post, and from which saved results?

These scripts redraw post figures from saved results and diagrams. None of them reruns a model. `primer_figures.py` draws the diagrams and some result charts, `figures.py` draws three result charts, and `crop_headers.py` copies two experiment figures without their drawn title band. The post's figures were later renumbered, and some were restyled, so the file names below keep the older numbers and the drawings can differ from the published ones.

The scripts use the original working-tree paths. Data folders are read as `experiments/loop-transformer/<name>/` (the parent of this folder), and figures are written to `posts/2026/images/40_loop_transformers/` two levels above that. In this repo the data folders sit in group folders such as `trained-range/`, so `ROOT` and `OUT` in each script must be pointed at them before a rerun.

## Figures written here

| Post figure | File the script writes | Script | Data in this repo |
|---|---|---|---|
| 01 | `01_architecture_overview.png` | `primer_figures.py` | none, diagram |
| 02 | `02_layers_and_loops.png` | `primer_figures.py` | none, diagram |
| 03 | `04_architecture_detail.png` | `primer_figures.py` | none, diagram |
| 04 | `05_stored_vs_compute.png` | `primer_figures.py` | safetensors headers of the two Llama siblings in the local Hugging Face cache |
| 06 | `07_reread_vs_once.png` | `primer_figures.py` | none, diagram |
| 07 | `08_training_unrolled.png` | `primer_figures.py` | none, diagram |
| 08 | `09_training_choices.png` | `primer_figures.py` | none, diagram |
| 09 | `48_booking_task.png` | `primer_figures.py` | none, diagram |
| 10 | `34_tool_call_depth.png` | `primer_figures.py` | `retrieval/booking-calls/results/estimates.csv` |
| 11 | `47_retrieval_tests.png` | `primer_figures.py` | none, diagram |
| 12 | `36_two_hop_by_loop.png` | `primer_figures.py` | `retrieval/two-hop-facts/results/diagnostics.json` |
| 13 | `49_tool_result_facts.png` | `primer_figures.py` | none, diagram |
| 14 | `51_tool_decision_accuracy.png` | `primer_figures.py` | `retrieval/agent-episodes/results/summary.json` |
| 15 | `18_answer_depth.png` | `figures.py` | `trained-range/ouro-depth-sweep/summary.json` |
| 16 | `19_nanbeige_depth_limit.png` | `crop_headers.py` | `trained-range/nanbeige-passes/results/depth-limit.png` |
| 17 | `60_regular_passes.png` | `primer_figures.py` | layer ranges from `trained-range/regular-layer-choice/PREREGISTRATION.md` |
| 18 | `59_llama_depth.png` | `figures.py` | `trained-range/regular-layer-choice/estimates.csv` |
| 19 | `20_state_anchor.png` | `figures.py` | `trained-range/growth-and-break/summary.json` |
| 20 | `70_state_swap.png` | `primer_figures.py` | none, diagram |
| 22 | `71_input_interventions.png` | `primer_figures.py` | none, diagram |
| 24 | `32_tracing_attention.png` | `crop_headers.py` | `one-rule/tracing-inside/tracing-attention.png` |
| 26 | `37_moe_in_loop.png` | `primer_figures.py` | none, diagram |

Other figures are drawn beside their experiments: 05 in [weight-values](../../weight-values), 21 in [homing-test](../../trained-range/homing-test), 29 in [moeut-router-signals](../../experts/moeut-router-signals), and 31 to 33 in [loops-vs-cot](../../written-steps/loops-vs-cot). No script in this repo draws figures 25, 27 and 30.

## Run

```sh
python primer_figures.py                    # or name single figures: python primer_figures.py booking_task
python figures.py
python crop_headers.py
```

The scripts need NumPy, Matplotlib and Pillow. `primer_figures.py` reads the booking results from `agent-tool-depth/`, the original name of `booking-calls`. It reads `diagnostics.json` and the agent `summary.json` at the top of their folders, where they sat in the original tree. Here they are under each folder's `results/`.
