# Code Pointer: loop Transformers

Code and results behind the Code Pointer post on loop Transformers. Each top-level folder is one group of experiments from the post. Each experiment folder has its own README, scripts and results. `common/` holds code shared by several experiments.

### [weight-values](weight-values/)

Does sharing a layer across loops change the numbers inside its weights?

### [retrieval](retrieval/)

Which step do extra loops improve, recalling a fact or combining two recalled facts?

| Folder | Question |
|---|---|
| [short-answers](retrieval/short-answers/) | Do extra loops change a model's answer to a short question, and does the answer get better or worse? |
| [booking-calls](retrieval/booking-calls/) | Do extra loops help a model write one exact tool call? |
| [two-hop-facts](retrieval/two-hop-facts/) | Do extra loops help a looped model combine two facts it stores, or only recall them? |
| [agent-episodes](retrieval/agent-episodes/) | Do extra loops help a looped model act as an agent, and which step of a tool call do they improve? |
| [agent-derived-calls](retrieval/agent-derived-calls/) | Do extra loops help a looped model compute a call argument from records it already has? |

### [life](life/)

Can a looped block learn a rule and keep applying it past its training depth? Small Transformers on Conway's Game of Life.

| Folder | Question |
|---|---|
| [life-loop](life/life-loop/) | Does one shared block run T times learn Life and keep advancing a board, compared with eight separate layers? |
| [life-layer-rules](life/life-layer-rules/) | Does every regular layer apply the same Life rule as the looped block, and does a regular layer work at another depth? |
| [life-fair](life/life-fair/) | With a target after every layer or loop, how long does each model keep producing the correct next board? |
| [life-small-banks](life/life-small-banks/) | How many distinct training boards does each model need to learn eight generations? |
| [life-regular-budget](life/life-regular-budget/) | With more updates, does the regular model learn eight generations? Sets the budget life-small-banks uses |

### [trained-range](trained-range/)

Past the depth a looped model was trained at, does it keep its answers, and does its state settle?

| Folder | Question |
|---|---|
| [ouro-depth-sweep](trained-range/ouro-depth-sweep/) | Do Ouro, Huginn and a regular Qwen keep their answers far past their trained depth? |
| [regular-layer-choice](trained-range/regular-layer-choice/) | Does a regular Llama keep its answers when some of its layers repeat, and does the choice of layers matter? |
| [nanbeige-passes](trained-range/nanbeige-passes/) | Does Nanbeige, trained at two passes, still write exact tool calls at one, three or four? |
| [growth-and-break](trained-range/growth-and-break/) | Does a 0.1% change to the carried state shrink or grow over 64 loops, and does growth predict where answers break? |
| [homing-test](trained-range/homing-test/) | After the whole state is replaced with another question's state, does the model return to its own answer? |
| [question-swap](trained-range/question-swap/) | How long does an old question keep its hold on the state, and does the model recover after a full swap? |
| [reread-intervention](trained-range/reread-intervention/) | On fixed weights, does removing or adding the re-read input change whether the state stays stable? |
| [moeut-depth](trained-range/moeut-depth/) | Does MoEUT, which reads its input once, break past its trained depth like Ouro? |
| [sibling-completions](trained-range/sibling-completions/) | Do the Llama siblings still write the right answer at more passes? Prompts and scorer reused by regular-layer-choice |
| [trained-depth-sweep](trained-range/trained-depth-sweep/) | Do Llama checkpoints trained at a higher mean depth keep gaining at more passes? Read by regular-layer-choice and mac-setup |

### [one-rule](one-rule/)

Does a loop keep applying a rule beyond its training length, and what training makes it do so?

| Folder | Question |
|---|---|
| [maze](one-rule/maze/) | Does a looped model trained on 9×9 mazes solve 17×17 mazes with more loops? |
| [maze-recipes](one-rule/maze-recipes/) | Do other training recipes keep the maze path past the trained depth? |
| [maze-film](one-rule/maze-film/) | Does the looped maze model learn a step it can repeat, and lose it later in training? |
| [repeat-control](one-rule/repeat-control/) | Does a regular stack keep its maze score better when it repeats its last pair or its middle pair? |
| [dynamics-classes](one-rule/dynamics-classes/) | Which one-dimensional systems, Rule 110 among them, can a shared layer pair keep simulating past 8 steps? |
| [rule110-tying](one-rule/rule110-tying/) | How close must a regular model's layers be pulled together before it runs Rule 110 for 72 steps? |
| [tying-dial](one-rule/tying-dial/) | Does a regular maze stack whose blocks are pulled toward a shared pair keep its score past its trained depth? |
| [recipe-robustness](one-rule/recipe-robustness/) | Does the training recipe change what extra loops do, on mazes and binary addition? |
| [practical-tracing](one-rule/practical-tracing/) | Does a one-layer loop learn to trace variable assignments with fewer programs than eight regular layers? |
| [tracing-inside](one-rule/tracing-inside/) | Does the tracing loop follow one hop of the chain per loop? |
| [nested-arithmetic](one-rule/nested-arithmetic/) | Does a loop trained on nesting depth 1 to 4 evaluate deeper expressions with more loops? |
| [finetune-keeps-dial](one-rule/finetune-keeps-dial/) | After fine-tuning on short pointer chains, do more passes help a Recurrent Llama on longer chains? |

### [experts](experts/)

Does a looped mixture of experts compute the same thing on every pass?

| Folder | Question |
|---|---|
| [moeut-routes](experts/moeut-routes/) | When does a MoEUT token settle on its experts, and does it need fresh choices on later visits? |
| [moeut-route-clamp](experts/moeut-route-clamp/) | Past its trained 9 passes, does MoEUT lose less when extra passes reuse trained expert choices? |
| [moeut-router-signals](experts/moeut-router-signals/) | Can router confidence tell a token when to stop, and how often does a looped MoE reuse an expert? |
| [loop-moe-rules](experts/loop-moe-rules/) | In a small looped MoE, do experts follow the rule case or the loop number? |

### [written-steps](written-steps/)

| Folder | Question |
|---|---|
| [loops-vs-cot](written-steps/loops-vs-cot/) | Do more loops replace written steps, make written steps matter less, or hide the steps the model does not write? |

### [did-not-hold](did-not-hold/)

Results that changed once a control was added.

| Folder | Question |
|---|---|
| [contrast-figures](did-not-hold/contrast-figures/) | Before any control, how early do looped and regular models agree with their final prediction? |
| [loop-words](did-not-hold/loop-words/) | With the same trained reader at every depth, is a looped model's middle state closer to its answer? |
| [highlighter-scale](did-not-hold/highlighter-scale/) | Does a looped model settle earlier on some kinds of text, and are its early predictions right? |
| [highlighter-answers](did-not-hold/highlighter-answers/) | When Ouro settles early on a digit question, is its answer right? |
| [typo-repair](did-not-hold/typo-repair/) | Do later loops move a misspelled word's state toward the correct word? |
| [edit-thought-vs-memory](did-not-hold/edit-thought-vs-memory/) | Does a looped model keep an edited fact longer when the weights are edited than when the state is? |
| [state-edit-duration](did-not-hold/state-edit-duration/) | How long must a state edit stay in place before the Recurrent Llama gives the new answer? |
| [exposure-ledger](did-not-hold/exposure-ledger/) | Is a shared weight more fragile under noise once the damage is counted per use? |
| [stopping-rule](did-not-hold/stopping-rule/) | Can a rule that sees only the loops so far pick an exit better than the best fixed depth? |
| [maze-mechanism](did-not-hold/maze-mechanism/) | Does each maze loop run one step of a search? |
| [reread-training](did-not-hold/reread-training/) | Does adding the input before every loop, and nothing else, make a small loop stable? |

The router-confidence result is in [experts/moeut-router-signals](experts/moeut-router-signals/).

### [methods](methods/)

| Folder | Question |
|---|---|
| [mac-setup](methods/mac-setup/) | Does the Mac mini reproduce the earlier Kaggle runs, and in which precision? |
| [kaggle-parity-extra](methods/kaggle-parity-extra/) | Do the Mac and Kaggle T4s give the same greedy tokens for Huginn, Nanbeige, Parcae and Dory? |

### [figures](figures/)

[post-figures](figures/post-figures/) has the scripts that draw the post's figures from the saved results in the folders above. The scripts were written for the original flat layout, `experiments/loop-transformer/<name>`, and need their paths pointed at these group folders to run here.

## Setup

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The scripts download the pinned Hugging Face checkpoints on first run. Model revisions are pinned by commit in each folder's `models.json` or preregistration. Experiments that ran on Kaggle list their extra pinned packages in their own README. The scripts that read saved results need only the packages above.

## Moved folders and large files

The experiments were written in one flat folder. Some scripts still read a sibling by its old path, such as `../maze/`. Each folder's README says where that sibling now lives. Some scripts also run `git show` against the original working tree to check their sources. Those checks do not run here.

Results archives larger than 20 MB, Kaggle screenshots and the LoRA adapters in `finetune-keeps-dial` are not included. Each folder's README lists what it leaves out. The summaries and smaller raw files the post's numbers come from are included.

