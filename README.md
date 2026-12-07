# Code Pointer: loop Transformers

Code and results behind the Code Pointer post on loop Transformers. Each folder is one experiment with its own README, scripts and results.

| Folder | Question |
|---|---|
| [weight-values](weight-values/) | Does sharing a layer across loops change the numbers inside its weights? |

## Setup

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The scripts download the pinned Hugging Face checkpoints on first run. Model revisions are pinned by commit in each folder's `models.json`.
