# Code Pointer: loop Transformers

Code and results behind the Code Pointer post on loop Transformers. Each top-level folder is one group of experiments from the post, and the repo holds only what those experiments use. Each experiment folder has its own README, scripts and results. `common/` holds code shared by several experiments.

### [weight-values](weight-values/)

Does sharing a layer across loops change the numbers inside its weights?

### [retrieval](retrieval/)

Which step do extra loops improve, recalling a fact or combining two recalled facts?

| Folder | Question |
|---|---|
| [booking-calls](retrieval/booking-calls/) | Do extra loops help a model write one exact tool call? |
| [two-hop-facts](retrieval/two-hop-facts/) | Do extra loops help a looped model combine two facts it stores, or only recall them? |
| [agent-episodes](retrieval/agent-episodes/) | Do extra loops help a looped model act as an agent, and which step of a tool call do they improve? |

### [trained-range](trained-range/)

Past the depth a looped model was trained at, does it keep its answers, and does its state settle?

| Folder | Question |
|---|---|
| [ouro-depth-sweep](trained-range/ouro-depth-sweep/) | Do Ouro, Huginn and a regular Qwen keep their answers far past their trained depth? |
| [regular-layer-choice](trained-range/regular-layer-choice/) | Does a regular Llama keep its answers when some of its layers repeat, and does the choice of layers matter? |
| [nanbeige-passes](trained-range/nanbeige-passes/) | Does Nanbeige, trained at two passes, still write exact tool calls at one, three or four? |
| [growth-and-break](trained-range/growth-and-break/) | Does a 0.1% change to the carried state shrink or grow over 64 loops, and does growth predict where answers break? |
| [homing-test](trained-range/homing-test/) | After the whole state is replaced with another question's state, does the model return to its own answer? |
| [reread-intervention](trained-range/reread-intervention/) | On fixed weights, does removing or adding the re-read input change whether the state stays stable? |

Three more folders hold prompts, adapters or saved results that these experiments read. The post does not report them.

| Folder | Read by |
|---|---|
| [question-swap](trained-range/question-swap/) | reread-intervention |
| [sibling-completions](trained-range/sibling-completions/) | regular-layer-choice |
| [trained-depth-sweep](trained-range/trained-depth-sweep/) | regular-layer-choice, sibling-completions and exposure-ledger |

### [one-rule](one-rule/)

Does a loop keep applying a rule beyond its training length, and what training makes it do so?

| Folder | Question |
|---|---|
| [practical-tracing](one-rule/practical-tracing/) | Does a one-layer loop learn to trace variable assignments with fewer programs than eight regular layers? |
| [tracing-inside](one-rule/tracing-inside/) | Does the tracing loop follow one hop of the chain per loop? |
| [nested-arithmetic](one-rule/nested-arithmetic/) | Does a loop trained on nesting depth 1 to 4 evaluate deeper expressions with more loops? |
| [finetune-keeps-dial](one-rule/finetune-keeps-dial/) | After fine-tuning on short pointer chains, do more passes help a Recurrent Llama on longer chains? |

### [experts](experts/)

Does a looped mixture of experts compute the same thing on every pass?

| Folder | Question |
|---|---|
| [moeut-routes](experts/moeut-routes/) | When does a MoEUT token settle on its experts, and does it need fresh choices on later visits? |
| [moeut-router-signals](experts/moeut-router-signals/) | Can router confidence tell a token when to stop, and how often does a looped MoE reuse an expert? |

### [written-steps](written-steps/)

| Folder | Question |
|---|---|
| [loops-vs-cot](written-steps/loops-vs-cot/) | Do more loops replace written steps, make written steps matter less, or hide the steps the model does not write? |

### [did-not-hold](did-not-hold/)

Results that changed once a control was added.

| Folder | Question |
|---|---|
| [loop-words](did-not-hold/loop-words/) | With the same trained reader at every depth, is a looped model's middle state closer to its answer? |
| [highlighter-answers](did-not-hold/highlighter-answers/) | When Ouro settles early on a digit question, is its answer right? |
| [typo-repair](did-not-hold/typo-repair/) | Do later loops move a misspelled word's state toward the correct word? |
| [exposure-ledger](did-not-hold/exposure-ledger/) | Is a shared weight more fragile under noise once the damage is counted per use? |
| [stopping-rule](did-not-hold/stopping-rule/) | Can a rule that sees only the loops so far pick an exit better than the best fixed depth? |
| [stopping-rule-space](did-not-hold/stopping-rule-space/) | The same test with the digit scored after the space. Prepared, not run |

[highlighter-scale](did-not-hold/highlighter-scale/) holds the passages and earlier results that loop-words and highlighter-answers read. The post does not report it.

### [figures](figures/)

[post-figures](figures/post-figures/) has the scripts that draw the post's figures from the saved results in the folders above, and a table of which script and data file each figure comes from.

## Setup

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The scripts download the pinned Hugging Face checkpoints on first run. Model revisions are pinned by commit in each folder's `models.json` or preregistration. The audits, analyses and figure scripts read saved results and need no GPU, except where a folder's README says that a raw archive is left out.

Most experiments ran in FP16 on Kaggle T4 GPUs with `transformers==4.55.0`, `tokenizers==0.21.4` and `accelerate==1.10.1`. Nanbeige needs `transformers==4.45.1`, and the MoEUT folders build their own environment. Where a folder needs other versions, its launcher or README names them.

## Moved folders and large files

The experiments were written in one flat folder. Three scripts still run `git show` against the original working tree to check their sources, so they stop here: `worker.py` in reread-intervention, `setup_inputs.py` in exposure-ledger and `run.py` in typo-repair. They are kept as they ran. Links in the preregistrations to design notes and earlier results also point into that tree. The code and preregistrations keep the experiments' working names, such as W4, K1 or A1.

Results archives larger than 20 MB, Kaggle screenshots and the LoRA adapters in `finetune-keeps-dial` are not included. Each folder's README lists what it leaves out. The summaries and smaller raw files behind most of the post's numbers are included. The exceptions are the scores of the practical-tracing run and the per-question rows of the first two-hop-facts run, whose folders say so. Experiments that the post does not report were removed. They remain in the Git history, up to commit `72b88d6`.

