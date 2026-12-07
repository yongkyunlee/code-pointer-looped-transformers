# Short answers

Do extra loops change a model's answer to a short question, and does the answer get better or worse?

This is the short-answer set in the post. It has 192 questions with a one-digit answer, 48 each of arithmetic, key lookup, color counting and digit ordering. A key-lookup question gives `elm=pine, pine=9` and asks for `elm`, whose answer is 9. Four pinned checkpoints answer every question at every depth.

| Model | Hugging Face repository | Revision | Depths |
|---|---|---|---|
| Ouro-1.4B | ByteDance/Ouro-1.4B | 574fa66cb8bf5abdc979642d01cf2b79b16bfab1 | loops 1, 2, 3, 4 |
| Ouro-2.6B | ByteDance/Ouro-2.6B | 1ed04250da1a9936042725d302e81c8fa2ab5abd | loops 1, 2, 3, 4 |
| Recurrent Llama | smcleish/Recurrent-Llama-3.2-train-recurrence-4 | c466903f9ab35d827438d6a3fffcca95c47a5c1e | loops 1, 2, 3, 4 |
| Regular Llama | smcleish/Llama-3.2-non-recurrent-posttrained | 004e96ace360c1a37c08f4555227136e845087b3 | layers 4, 8, 12, 16 and 14 |

The working name of the experiment was "highlighter answers", so the notebook and the raw archive keep that name.

## Method

The arithmetic and lookup questions are the 96 test questions of an earlier run (Wave 1), with the final gold digit removed. Counting and ordering are new. Each of four seed panels (101, 202, 303, 404) has 12 questions per task. `build_corpus.py` rebuilds [corpus.jsonl](corpus.jsonl) from the Wave 1 corpus and solves every question again from its text, so every gold answer is checked twice.

Each model sees only the prompt and greedily generates up to six tokens at each depth, stopping at its end-of-sequence token. For Regular Llama, the final normalization and output head are applied after the chosen layer, and every generated token uses that same layer. Layer 14 matches the 14 blocks that Recurrent Llama runs at one loop (4 prelude, 6 core, 4 coda).

The score reads the first whole integer after optional whitespace and compares it with the gold digit. A reply of ` 7` gets credit for 7, and `17` or `7.5` gets none. Between two adjacent depths, a fix is a wrong answer that becomes right and a break is a right answer that becomes wrong. Intervals come from 2,000 paired bootstrap draws that resample questions within task and seed.

`measure.py` ran on one Kaggle notebook with two T4 GPUs in FP16. On the first question of each seed it also compared every depth's logits with a separately computed reference. All 68 comparisons matched exactly. `audit.py` checks the archive against the local corpus, worker and preregistration, then scores all 3,264 item and depth rows.

The plan was written in [PREREGISTRATION.md](PREREGISTRATION.md) before the Kaggle run, and `PREREGISTRATION.sha256` holds its hash. The raw archive contains the same file, and `audit.py` fails if the two differ. The preregistration calls the Wave 1 corpus "the adjacent Wave 1 corpus" and the Wave 1 run "highlighter-scale". Both are in [wave1/](wave1/) here.

## Results

| Planned comparison | Result |
|---|---|
| Correct answers at each depth | Ouro-2.6B 41, 53, 72, 94 of 192 from 1 to 4 loops. Ouro-1.4B 51, 64, 75, 75. Recurrent Llama 83 at every loop. Regular Llama 0, 0, 5, 88 at layers 4, 8, 12, 16 |
| Fixes and breaks at each step | Ouro-2.6B's fourth loop fixed 24 answers and broke 2. Recurrent Llama fixed and broke 8 at loop 2, 5 at loop 3 and 2 at loop 4, so 15 fixes and 15 breaks hide behind a flat 83. Ouro-1.4B's fourth loop fixed 11 and broke 11 |
| Recurrent Llama loop 1 against Regular Llama layer 14, same block count | 83 against 46 correct, a difference of +19.3 points (12.5 to 26.0). At the final exits, 83 against 88, −2.6 points (−8.3 to +3.1) |
| Wave 1 arithmetic misses where Ouro-1.4B's first token was a space | 7 of the 30 hid a correct answer. Ouro-1.4B's loop 4 arithmetic score rises from 14 to 21 of 48 |
| Ouro-1.4B lookup, loop 2 against loop 4 | 36 to 25 of 48. Eleven of the twelve lost answers stopped starting with an integer, and some wrote the value after a name, as in `pine=9`. A post hoc rule that accepts a value assigned to the queried name gives 36 to 32, and its interval includes zero |
| Does the depth where the answer stops changing predict correctness on a held-out seed | Lowers Ouro-1.4B's Brier score by 0.041 (0.008 to 0.064). The intervals include zero for the other three models, and for Ouro-1.4B under the post hoc lookup rule |

Even at 4 loops, Ouro-2.6B answered 17 of 48 counting and 13 of 48 ordering questions correctly.

![Generated answers by depth for the first question of each task](results/answers-by-depth.png)

- `results/summary.json`, all counts, fixes, breaks, intervals and held-out scores. The depth counts are under `models.<model>.subgroups["all/all"].depth`, with `ouro26` for Ouro-2.6B and `retro` for Recurrent Llama
- `results/items.csv`, the answer, score and fix or break for every question, model and depth
- `results/all-answers.html`, every question side by side across models and depths
- `results/lookup-sensitivity.json` and `results/lookup-items.csv`, the post hoc lookup rescoring
- `results/answers-by-depth.png`, `results/accuracy-by-task.png`, `results/lookup-answer-formats.png` and `results/settle-and-correctness.png`, the figures
- `results/highlighter-answers-results.zip`, the raw generations, worker logs and control checks from Kaggle
- `wave1/corpus.jsonl` and `wave1/highlighter-scale-results.zip`, the Wave 1 corpus and raw results that `build_corpus.py` and `audit.py` read

## Run

The analysis needs NumPy and Pillow, plus Arial or DejaVu Sans for the figures. It does not download a model.

```sh
sh reproduce.sh    # rewrites everything in results/ except the archive
```

The steps inside `reproduce.sh` are

```sh
python build_corpus.py --check --source wave1/corpus.jsonl    # rebuilds corpus.jsonl and checks it byte for byte
python audit.py results/highlighter-answers-results.zip       # writes results/summary.json and results/items.csv
python lookup_audit.py results/highlighter-answers-results.zip    # writes the lookup sensitivity files
python figures.py          # writes the four PNGs and results/all-answers.html
python lookup_figure.py    # writes results/lookup-answer-formats.png
```

Run from the saved archive, every output matches the committed file byte for byte.

The generations came from [highlighter-answers.ipynb](highlighter-answers.ipynb), which embeds `corpus.jsonl`, `build_corpus.py`, `measure.py` and `PREREGISTRATION.md` and runs `measure.py` once per model. `python build.py` rebuilds the notebook from those files and `../common/build_notebook.py`. `measure.py` runs only inside a Kaggle session with one T4 per worker and needs `transformers` as well as `torch`.

## Limits

Each task has 48 questions, so a single step's fixes and breaks rest on a few dozen answers. The questions are short and synthetic, and they all end in one digit. The scores depend on the answer format the scorer accepts, as the lookup rescoring shows. Regular Llama's early layers are read with an output head trained for its last layer, which handicaps it below layer 16. The run stops at 4 loops, the depth these checkpoints were trained at, so it says nothing about loops beyond that.

The screenshot of the private Kaggle version is left out.
