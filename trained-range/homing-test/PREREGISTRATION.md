# M12 · Homing test: where a looped model's answer goes after its state is replaced

## Question

At loop 8, replace a looped model's entire hidden state, at every position, with a mix of its own state and the state of a different question: h = (1 − t)·h_own + t·h_donor. Then keep looping to loop 64 and record two numbers at every loop: the probability of the recipient's own answer and of the donor's answer. Do the answers return to their own question ("home"), stay with the donor, or go to neither? How do the answers move over loops, and how does the result depend on t and on the model?

The question-swap run (00zzj, P2) counted recoveries after a full wipe using top tokens only. This run records both probabilities at every loop, adds partial strengths, and requires donors that the model answers correctly, so the donor's answer is a real destination.

## Models and precision

Adapters, pins and precisions are copied from question-swap at 1f1b8d22 (main): `adapter.py`, `prepare.py`, `attention.py`, `gates.py`, `models.json`, `prompts.jsonl`, `pairs.jsonl`.

| Model | Native depth | Re-reads the prompt | Precision |
|---|---:|---|---|
| Recurrent Llama 4 (`llama4`) | 4 | Yes | FP32 |
| Recurrent Llama 32 (`llama32`) | 32 | Yes | FP32 |
| Huginn-0125 (`huginn`) | 32 | Yes | FP16, as in question-swap |
| Ouro-1.4B (`ouro`) | 4 | No | FP16, as in question-swap |
| Regular Llama sibling (`regular`) | 16 layers | No loop | FP16, as in question-swap |

Mac mini, Apple M6, 32 GiB, MPS, math attention. Recurrent and Huginn initial states use each prompt's stored seed. Base and donor runs of a pair use their own stored seeds, as in question-swap.

## Panel

From `prompts.jsonl` (2,057 prompts in four families), in file order. A prompt is usable for a model when its greedy next token equals its gold token at native depth and at loop 8 (layer 16 only for the regular model). A recipient's donor is a usable prompt of the same family and token length with a different gold token, chosen by the smallest `digest("homing/" + recipient id + "/" + donor id)`. Recipients are taken in file order until 300 have a donor. A model with fewer than 100 recipients is reported and left out of the figures.

## Conditions

For each recipient and t in {0, 0.25, 0.5, 0.75, 1}: run to loop 8, replace the state at all positions with the mix, continue to loop 64 (layer 16 for the regular model). t = 0 is the clean run. The donor state comes from the donor's own clean run at loop 8. At every loop after the wipe record the full-vocabulary softmax probability of the own gold token and the donor gold token, and the top token. Before the wipe record the same for loops 1 to 8.

The regular model is a reference only. It has no loop, so its intermediate layers are not read. At t = 1 it computes the donor's prompt exactly from layer 9 on, so its result at t = 1 follows by construction.

## Gates

1. Parity and controls from `gates.parity` (native against manual replay, self-swap and zero-step controls).
2. The t = 0 condition reproduces the clean trajectory exactly on the first batch.
3. At least 100 recipients per model.

## Outcomes

At each loop a recipient is **home** when the top token is its own gold, **taken** when the top token is the donor's gold, and **neither** otherwise.

## Predictions

- H1, homing: at t = 1, the three re-reading models have at least 90% of recipients home at loop 24 (16 loops after the wipe). Ouro has at most 10% home at loop 24.
- H2, Ouro's destination: at t = 1, at least 50% of Ouro's recipients are taken at loop 12. By loop 48 the taken share is lower than at loop 12.
- H3, dose: for each re-reading model the median number of loops to return home is nondecreasing in t over {0.25, 0.5, 0.75, 1}, and at least 90% are home at loop 64 for every t. For Ouro the home share at loop 24 decreases as t increases.
- H4, regular reference: the taken share at layer 16 increases with t and is 100% at t = 1.

Intervals: 95% percentile intervals from 10,000 bootstraps over recipients, seed 11039.

## Figures

1. The homing animation: a scatter of P(donor answer) against P(own answer) per recipient, one frame per loop, one panel per model, at t = 1. GIF and a static strip of selected loops.
2. Home, taken and neither shares against loops after the wipe, one panel per model, at t = 1.
3. Dose: home share at loop 24 against t, one line per model.
4. A plain-language card generated from summary.json.
