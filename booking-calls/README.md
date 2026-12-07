# Booking calls

Do extra loops help a model write one exact tool call?

Each prompt holds a shipping request, two ID lookups and a carrier check. The model must write one JSON booking call with the right tool and two integer IDs. The test runs Ouro-1.4B and Ouro-2.6B at several loop counts, the four recurrent Llama checkpoints of McLeish et al. ([arXiv 2511.07384](https://arxiv.org/abs/2511.07384)) at several loop counts, and their regular 16-layer Llama sibling once.

## Method

[tasks.py](tasks.py) writes the prompts and scores the answers. A prompt looks like this.

```text
Book a shipment. For each ID, use the number in the request if supplied; otherwise use that lookup's result. Use the checked carrier if its service check succeeds. If the check returns an error, book with the other carrier. The tools are book_air(parcel, depot) and book_rail(parcel, depot). Write one JSON call on one line: {"name":"TOOL","arguments":{"parcel":INTEGER,"depot":INTEGER}}.

Request: Book shipment. Parcel: -. Depot: -.
lookup_parcel({}) -> {"parcel":769}
lookup_depot({}) -> {"depot":146}
check_service({"carrier":"air"}) -> {"status":"error","code":"UNAVAILABLE"}
Call:
```

The correct answer is `{"name":"book_rail","arguments":{"parcel":769,"depot":146}}`. The request supplies zero, one or both IDs, and the model must take each missing ID from its lookup and ignore the lookup otherwise. A failed check means the model must book the other carrier. Each error prompt has a success twin that checks the other carrier and needs the same answer.

The 192 prompts cross 4 data seeds, 2 shipments per seed, 3 counts of IDs taken from lookups, 2 check results, 2 instruction wordings and 0 or 2 worked examples. Every model and loop count sees the same 192 strings.

Each model decodes greedily in FP16 until the end of its first nonblank line, EOS or 48 tokens, with no grammar, tool list or JSON repair. `score` in `tasks.py` counts a call as exact only if the full line parses as JSON, names the right tool and has exactly the two integer IDs. Before the sweep, each worker compares its cached generation with an uncached reference forward on the full vocabulary, and stops if they differ beyond fixed limits. [results/reference-checks.csv](results/reference-checks.csv) holds those 80 checks.

Intervals are 95% Student t intervals over the four seed means. The predictions and analysis were written in [PREREGISTRATION.md](PREREGISTRATION.md) before the first model run, and `PREREGISTRATION.sha256` holds its hash from that time. Its links point into the original working tree and do not resolve here. The run used two Tesla T4 GPUs on Kaggle. Kaggle version 2 ran the five Llama checkpoints. Both Ouro workers failed there because the released Ouro cache did not work with the pinned Transformers library. Version 3 replaced the cache and ran the two Ouro checkpoints with the same prompts and scorer. [results/provenance.json](results/provenance.json) records both runs.

## Results

Exact calls out of 192, from [results/estimates.csv](results/estimates.csv) (rows with `contrast=value`, `stratum=all`, `metric=exact`; `mean` times 192).

| Model | 1 loop | 2 loops | 3 loops | 4 loops | 8 loops |
|---|---:|---:|---:|---:|---:|
| Ouro-2.6B | 23 | 36 | 83 | 92 | 83 |
| Ouro-1.4B | 24 | 39 | 66 | 79 | 57 |

Both Ouro models were trained with up to 4 loops. The recurrent Llama checkpoints made 0 exact calls at every loop count tested (1 to 64), and the regular Llama sibling made 0.

The two worked examples raised Ouro-2.6B at 4 loops from 0 to 92 of 96 prompts (`stratum=shots=0` and `shots=2`).

| Planned comparison | Result |
|---|---|
| Ouro, 8 loops minus 4 loops, exact calls | Ouro-1.4B −11.5 points [−21.8, −1.2]. Ouro-2.6B −4.7 points [−6.3, −3.0]. Lower on every seed for both |
| Recurrent Llama, twice its training mean minus its training mean | 0 in all four checkpoints. None made an exact call at any loop count |
| 4 loops after an error and 2 after a success, against fixed 4 loops. Passes if exact calls drop by at most 5 points and cost falls | Fails on Ouro. Ouro-1.4B 79 to 49, Ouro-2.6B 92 to 56, with about a quarter less decoder work. Passes on recurrent Llama only because both settings score 0 |
| Same rule reversed, 2 loops after an error and 4 after a success | Ouro-1.4B 69, Ouro-2.6B 72 |
| Ouro's exit gate picks the loop count from the first generated token | Ouro-1.4B 73, Ouro-2.6B 83, at about 1.8 times the cost of fixed 4 loops, because the gate needs a 4-loop pass over the prompt first |

[results/policy-checks.csv](results/policy-checks.csv) holds the pass or fail for each rule. On error prompts, Ouro-1.4B went from 17 exact calls at 2 loops to 27 at 4 and 25 at 8, and Ouro-2.6B from 24 to 44 to 37. On success prompts the counts were 22, 52 and 32, and 12, 48 and 46.

![Tool calls at different loop counts](results/tool-call-depth.png)

- `results/estimates.csv`, every score, cost and paired contrast by model, loop count and prompt condition, with per-seed values and intervals
- `results/policy-checks.csv`, the routing rules against fixed depth
- `results/pilot-counts.csv`, the 12-prompt pilot each checkpoint ran before its sweep
- `results/reference-checks.csv`, the cached against uncached logit checks
- `results/rows.jsonl.gz`, all 4,608 generated calls with prompts, outputs, token IDs and costs
- `results/pilot.jsonl.gz`, the 84 pilot calls
- `results/provenance.json`, the Kaggle runs, source hashes and the hashes of the two row files
- `results/tool-call-depth.png`, `results/tool-call-components.png` and `results/tool-call-conditions.png`, the figures

## Run

From saved outputs, with Python and Pillow (installed with matplotlib from `requirements.txt`).

```sh
python rebuild.py --stage /tmp/booking-raw          # rescores every call, writes results/*.csv except reference-checks.csv
python figure.py /tmp/booking-raw/rows.jsonl --out results   # writes the three figures
```

`rebuild.py` checks the row files against the hashes in `provenance.json`. Both commands reproduce the saved files byte for byte.

The model run needs Kaggle with two T4 GPUs and internet.

```sh
python build.py               # writes agent-tool-depth.ipynb for all seven checkpoints
python build.py --retry-ouro  # writes the Ouro-only notebook that ran as Kaggle version 3
```

The notebook in this folder is the version 3 notebook. It embeds `models.py`, `tasks.py`, `audit.py`, `worker.py` and the preregistration, and starts one `worker.py` process per checkpoint. `models.py` holds the pinned checkpoint revisions and the decoders, and refuses to run outside Kaggle on a T4. `build.py` imports the notebook setup from [../common/build_notebook.py](../common/build_notebook.py). The files keep the experiment's working name, agent-tool-depth.

## Limits

One task with one fixed answer format, eight shipments and one pair of worked examples. The test measures a single call after supplied tool replies, not a multi-step episode or recovery from the model's own mistakes. Four seeds give wide intervals, and all seeds share the same weights. The Llama checkpoints scored 0 throughout, so they say nothing about how depth changes a correct call. The recurrent Llama checkpoints sampled loop counts during training, so twice the training mean is not an unseen depth. The cost counts decoder-block work per token and does not equal latency or FLOPs across model sizes.

The two Kaggle result archives (about 28 MB and 5 MB) are not included. They hold the reference logits behind `reference-checks.csv`, the worker logs and copies of the sources. The generated calls from both archives are in `results/rows.jsonl.gz` and `results/pilot.jsonl.gz`, which is all `estimates.csv` needs.
