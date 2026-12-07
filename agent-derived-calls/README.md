# Agent derived calls

Do extra loops help a looped model compute a call argument from records it already has, without a tool call in between?

In [../agent-episodes](../agent-episodes/) every argument is copied from the task or read from one tool result. Here each item is one forced call over a transcript that already holds every needed record, and the amount of hidden work behind the argument varies while the tool, the format and the candidate calls stay fixed.

- **chain.** The A2 order chains with every record known. The model must book a shipment for an order whose depot is `h` ∈ {1, 2, 3, 4, 6} records away. The legal calls are the four depots in view, so chance is 25%. 128 items per `h`, and the first 64 are the same episodes as A2.
- **ops.** A purchase over 5 offers and 5 sellers. `k` = 0 takes a named seller's offer, 1 the cheapest, 2 the cheapest in stock, 3 the cheapest in stock from a seller in a named region. Chance is 20%. 160 items, each shown with all four tasks.

Each part runs in two arms. The hidden arm gives only the records. The written arm adds a `Thought:` line with every intermediate except the last step.

## Method

[a5env.py](a5env.py) builds the items from the A2 simulator in `envs.py`. [worker.py](worker.py) scores one forced call per item with the same restricted decoding as A1 to A4. `engine.py`, `envs.py` and `ae_worker.py` are symlinks to `engine.py`, `envs.py` and `worker.py` in [../agent-episodes](../agent-episodes/), so the imports match the original run.

Models are Ouro-1.4B and Ouro-2.6B at 1 to 4 loops, Recurrent Llama 4 at 1, 2, 4 and 8, and the regular Llama sibling and Qwen2.5-1.5B at their single pass, in FP16 on two Kaggle T4 GPUs. Ouro-2.6B ran out of memory on the first item of the first run. Its rows come from a rerun with `--outer`, which holds one cached prefix at a time. The first run's partial rows are in `run1-oom/` inside the raw zip.

The predictions were written in [PREREGISTRATION.md](PREREGISTRATION.md) before the Kaggle run, while A1 to A4 were still running, and `PREREGISTRATION.sha256` holds its hash.

## Results

| Prediction | Result |
|---|---|
| A5a. In the hidden chain arm, the 2 to 4 loop gain grows with `h`, for both Ouro sizes | Not supported. Ouro-2.6B gained +1, +20, +46, +42 and +2 points at `h` = 1, 2, 3, 4, 6. Ouro-1.4B peaked at +21 and fell to −9 at 6 hops |
| A5b. In the hidden ops arm, the gain at `k` = 3 exceeds the gain at `k` = 1 by at least 5 points | Passes the threshold, but `k` = 1 is flawed. Its gold offer, the cheapest, is always out of stock |
| A5c. The hidden arm gains more from loops than the written arm | Mixed. For Ouro-1.4B the written arm gained more. For Ouro-2.6B the hidden arm gained more at 3 and 4 hops, where the written arm was already high at 2 loops |
| A5d. Fewer errors pick the offer that drops one constraint | Not supported at `k` = 3 |
| A5e. The settle loop of the argument tokens rises with `h` and `k` | Supported, weakly. It stopped rising after 3 or 4 hops |
| A5f. Forced calls against A2's free arm on the same episodes, no direction predicted | Fetching records one call at a time scored higher than following the chain with every record in view |
| A5g. Recurrent Llama 4 beats the regular sibling at the largest `h` and `k` | Not supported. Both stayed within 4 points of chance |

A written `Thought:` line with the chain IDs raised Ouro-2.6B at 6 hops and 4 loops from 23% to 97%, and Ouro-1.4B at 4 hops from 41% to 92%.

The post's claims from this experiment are mapped to fields in the table in [../agent-episodes/README.md](../agent-episodes/README.md#numbers-in-the-post).

## Files

- [a5env.py](a5env.py), the chain and ops items and their prompts
- [worker.py](worker.py), scores one model at every planned depth and arm and writes JSONL rows
- [launch.py](launch.py), the Kaggle launcher. `--rerun` runs Ouro-2.6B on A5 and Huginn on A2 from `../agent-episodes`
- [analyze.py](analyze.py), scores the rows against the preregistration, writes `results/summary.json`
- `results/agent-derived-calls-raw.zip`, every row from the runs (0.7 MB, 11 MB unpacked)
- `results/summary.json`

## Run

```sh
python launch.py            # on a Kaggle notebook with two T4 GPUs, about 2 hours
python launch.py --rerun    # Ouro-2.6B with --outer, and Huginn on A2
unzip results/agent-derived-calls-raw.zip -d /tmp
unzip ../agent-episodes/results/agent-episodes-raw.zip -d /tmp
python analyze.py /tmp/agent-derived-calls-raw /tmp/agent-episodes-raw   # writes results/summary.json
```

The workers need the same packages as [../agent-episodes](../agent-episodes/README.md#run). `analyze.py` needs only `numpy`. Its second argument adds A5f, which compares with A2's rows.

## Limits

The `k` = 1 level is flawed, so A5b and the `k` = 1 results are not evidence about loops. Each part uses one prompt format and one set of demonstrations. The symlinks need a file system that keeps them, and on Windows the three linked files have to be copied in by hand.
