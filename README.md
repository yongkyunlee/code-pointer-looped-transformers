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

### [trained-range](trained-range/)

Past the depth a looped model was trained at, does it keep its answers, and does its state settle?

| Folder | Question |
|---|---|
| [growth-and-break](trained-range/growth-and-break/) | Does a 0.1% change to the carried state shrink or grow over 64 loops, and does growth predict where answers break? |

## Setup

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The scripts download the pinned Hugging Face checkpoints on first run. Model revisions are pinned by commit in each folder's `models.json` or preregistration. Experiments that ran on Kaggle list their extra pinned packages in their own README. The scripts that read saved results need only the packages above.
