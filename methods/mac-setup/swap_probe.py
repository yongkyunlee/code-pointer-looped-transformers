"""Measure fresh, warm-cache loads from largest to smallest when the first sweep saw swap-ins."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from reference import ROOT, PINS

RAW=ROOT/"raw"

def observe(name,trial):
    import torch
    from check_native import swap
    from native import load
    measure=json.loads((RAW/f"capacity-{name}.json").read_text())
    before_idle=swap()
    time.sleep(2)
    before=swap()
    start=time.monotonic()
    model,_=load(name,getattr(torch,measure["dtype"].split("-")[0]))
    torch.mps.synchronize()
    seconds=time.monotonic()-start
    after=swap()
    assert sum(p.numel() for p in model.parameters())==measure["parameters"]
    record=dict(model=name,trial=trial,dtype=measure["dtype"],revision=PINS[name]["revision"],
                parameters=measure["parameters"],idle_start=before_idle,swap_before_load=before,
                swap_after_load=after,load_seconds=seconds)
    (RAW/f"swap-{name}-{trial}.json").write_text(json.dumps(record,indent=2)+"\n")

def quiet(row):
    before,after=row["swap_before_load"],row["swap_after_load"]
    return all(before[k]==after[k] for k in ("swapins","swapouts")) and after["used_mib"]<=before["used_mib"]

def run():
    capacities=[json.loads((RAW/f"capacity-{n}.json").read_text()) for n in PINS]
    for entry in sorted(capacities,key=lambda r:r["parameters"],reverse=True):
        if quiet(entry): return
        name=entry["model"]
        for trial in (1,2):
            python=Path.home()/".venvs"/PINS[name]["venv"]/"bin/python"
            with (RAW/f"swap-{name}-{trial}.log").open("w") as f:
                subprocess.run([str(python),str(Path(__file__)),name,str(trial)],check=True,
                               stdout=f,stderr=f,env=dict(os.environ,HF_HUB_OFFLINE="1"))
            saved=json.loads((RAW/f"swap-{name}-{trial}.json").read_text())
            print(name,trial,quiet(saved),flush=True)
            if quiet(saved): return

if __name__=="__main__":
    if len(sys.argv)==1: run()
    else: observe(sys.argv[1],int(sys.argv[2]))
