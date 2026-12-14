"""Check whether replacing a tensor with an identical copy changes any W4 digit score."""
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import argparse
from contextlib import nullcontext
import gc
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from intervene import Damage, SEEDS, TYPES
from panels import Digits
from setup_inputs import sha, write


def verify(raw):
    sys.path.insert(0, str(raw / "source"))
    from attention import fp32_attention
    torch.set_num_threads(4)
    output = {}
    for key in ("llama4", "regular"):
        start = time.monotonic()
        with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH), fp32_attention() if key=="llama4" else nullcontext():
            panel = Digits(key, raw, 32)
            baseline = np.array(json.loads((raw/("gate-"+key+".json")).read_text())["digit_logits"])
            checks = []
            for matrix in TYPES:
                for group in (("shared","first") if panel.tied else ("one","six")):
                    intervention = Damage(panel,matrix,group,SEEDS[0])
                    with intervention.apply(0.) as (errors,counts):
                        pred,scores = panel.predictions()
                    assert all(error == 0 for error in errors)
                    checks.append(dict(matrix=matrix,group=group,**counts,
                                       changed_digits=int((pred != baseline.argmax(1)).sum()),
                                       max_abs_logit=float(np.abs(scores-baseline).max())))
                    del intervention
            output[key] = dict(checks=checks, elapsed_s=time.monotonic()-start)
            del panel
        gc.collect()
        torch.mps.empty_cache()
    write(raw/"zero-noise.json",dict(source_sha256=sha(Path(__file__).read_bytes()),models=output))
    for key,row in output.items():
        print(key,"changed digits",sum(c["changed_digits"] for c in row["checks"]),
              "maximum digit logit difference",max(c["max_abs_logit"] for c in row["checks"]),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("raw",type=Path)
    verify(parser.parse_args().raw.resolve())
