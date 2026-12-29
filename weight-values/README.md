# Weight values

Does sharing a layer across loops change the numbers inside its weights?

McLeish et al. ([arXiv 2511.07384](https://arxiv.org/abs/2511.07384)) built a looped Llama from Llama-3.2-1B with a 4-layer prelude, a 6-layer core that runs several times and a 4-layer coda. They released checkpoints trained at a mean of 4, 8, 16 and 32 loops, and a regular 16-layer sibling trained on the same data. This experiment compares every looped layer with the regular sibling's layer that started from the same parent layer.

The prelude and coda run once in each model, so their pairs show how far separate training alone moves a layer. The core pairs show whether looping adds to that.

## Method

Each layer has seven weight matrices: q, k, v and o in attention, and gate, up and down in the MLP. For each looped matrix `W` and its regular counterpart `S`:

- **Relative distance** `‖W − S‖_F / ‖S‖_F`. 0 means the matrices are identical, and 1 means the difference is as large as `S`.
- **Value ratios** `W / S` of the RMS of the entries, the largest singular value, the stable rank, the kurtosis and the share of entries beyond 6 standard deviations.

The core gives 6 × 7 = 42 pairs per checkpoint and the prelude and coda give 8 × 7 = 56. Each group is summarized by its median, per matrix type and pooled.

Before measuring, `measure.py` checks the layer pairing: each looped matrix must have its highest cosine similarity with the regular layer it was built from. All 392 matrices pass.

The predictions were written in [PREREGISTRATION.md](PREREGISTRATION.md) before any measurement, and `PREREGISTRATION.sha256` holds its hash from that time. The preregistration names `../mac-setup/models.json`, the pin file of the original working tree. The same pins are in [models.json](models.json) here.

## Results

| Prediction | Result |
|---|---|
| P1. At 4 loops, the core sits further from its regular counterpart than the control does, in at least 5 of 7 matrix types | Not supported. 3 of 7 |
| P2. The core's pooled distance increases from 4 to 32 loops, more than the control's | Supported. Core +4.3%, control +0.6% |
| P3. No direction predicted for the value ratios. A core effect needs the core median outside the control range at 4 loops, with the same sign in at least 3 of 4 checkpoints | 32 of 35 core medians stay inside the control range. The other 3 meet the rule and are within 8% of the regular layers: RMS of gate (−4.0%), stable rank of gate (−7.2%) and stable rank of up (+4.2%) |

![Change in distance from the regular layer by training depth](results/weight-values.png)

- `results/raw.json`, per-matrix measures for every checkpoint
- `results/summary.json`, the prediction summaries
- `results/weight-values.png`, the change relative to the 4-loop checkpoint. The post's figure 05 plots the distances themselves and is drawn by [primer_figures.py](../figures/post-figures/primer_figures.py)

## Run

```sh
python measure.py    # about 7 minutes on an M-series Mac CPU, writes results/raw.json
python analyze.py    # writes results/summary.json
python figure.py     # writes results/weight-values.png
```

`measure.py` downloads about 26 GB of FP32 safetensors for the five checkpoints.

## Limits

One parent model, one training recipe and four checkpoints that may share most of their training. With 6 core layers and 8 control layers per checkpoint, the results have no p-values or error bars. Weight values do not show what the layers compute.
