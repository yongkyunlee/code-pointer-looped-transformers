# Code Pointer: loop Transformers

Code and results behind the Code Pointer post on loop Transformers. Each folder is one experiment with its own README, scripts and results.

| Folder | Question |
|---|---|
| [weight-values](weight-values/) | Does sharing a layer across loops change the numbers inside its weights? |
| [short-answers](short-answers/) | Do extra loops change a model's answer to a short question, and does the answer get better or worse? |
| [booking-calls](booking-calls/) | Do extra loops help a model write one exact tool call? |
| [two-hop-facts](two-hop-facts/) | Do extra loops help a looped model combine two facts it stores, or only recall them? |
| [agent-episodes](agent-episodes/) | Do extra loops help a looped model act as an agent, and which step of a tool call do they improve? |
| [agent-derived-calls](agent-derived-calls/) | Do extra loops help a looped model compute a call argument from records it already has? |

## Setup

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The scripts download the pinned Hugging Face checkpoints on first run. Model revisions are pinned by commit in each folder's `models.json` or preregistration. Experiments that ran on Kaggle list their extra pinned packages in their own README. The scripts that read saved results need only the packages above.
