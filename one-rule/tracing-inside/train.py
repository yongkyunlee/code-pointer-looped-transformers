"""Refit practical-tracing models on CPU and save weights. Usage: python train.py SEED SIZE ARM"""
import json
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "practical-tracing"))
import tracing as T  # noqa: E402

torch.set_num_threads(2)
seed, size, arm = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
(HERE / "weights").mkdir(exist_ok=True)
model, meta = T.fit(seed, size, arm, "cpu", log_every=2048)
meta["score"] = T.score(model, "cpu")
torch.save(model.state_dict(), HERE / "weights" / f"{seed}-{size}-{arm}.pt")
(HERE / "weights" / f"{seed}-{size}-{arm}.json").write_text(json.dumps(meta, indent=1))
print("hop8", meta["score"]["8"]["exact"], "hop16", meta["score"]["16"]["exact"], flush=True)
