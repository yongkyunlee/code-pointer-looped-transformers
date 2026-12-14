"""Run a single model serially on MPS. Receipts cover loading and synchronization."""
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import resource
import subprocess
import threading
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from adapter import Adapter
from measure import gate, gate_pass, growth
from native import PINS

ROOT = Path(__file__).resolve().parent
BANK = [json.loads(s) for s in (ROOT/"prompts.jsonl").read_text().splitlines()]


def save(path, obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def stages(name, command, out, batch):
    ad = Adapter(name)
    # Release staging buffers from conversion of the cached checkpoint to FP32.
    torch.mps.synchronize()
    torch.mps.empty_cache()
    seqs = [ad.encode(r["text"]) for r in BANK]
    save(out/"tokens.json",dict(zip([r["id"] for r in BANK],seqs,strict=True)))
    horizon = 4 if name in ("dory","nanbeige") else 64
    if command in ("gate","growth"):
        if not (out/"gate.json").exists():
            rows = gate(ad)
            passed = gate_pass(rows)
            save(out/"gate.json",dict(passed=passed,probes=rows))
            print("gate",name,passed,rows,flush=True)
        if command=="gate": return
    if not json.loads((out/"gate.json").read_text())["passed"]:
        print("Stopped at the numerical gate",name,flush=True)
        return
    torch.mps.synchronize()
    torch.mps.empty_cache()
    if command=="break":
        from answers import measure_answers
        measure_answers(ad, BANK[:20],seqs[:20],horizon,out, batch)
        return
    for tangent in (False,True):
        indices = list(range(0,100,10 if tangent else 1))
        indices.sort(key=lambda i:len(seqs[i]))
        count=min(batch,4) if tangent else batch
        for start in range(0,len(indices),count):
            group=indices[start:start+count]
            path=out/("jvp" if tangent else "finite")/("-".join(map(str,group))+".json")
            if path.exists(): continue
            save(path,growth(ad,BANK,seqs,group,horizon,tangent))
            print(name,path.parent.name,start+len(group),"/",len(indices),flush=True)


def run(name,command,batch):
    out=ROOT/"raw"/name
    out.mkdir(parents=True,exist_ok=True)
    code={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/"worker.py",ROOT/"native.py",ROOT/"adapter.py",ROOT/"measure.py",ROOT/"answers.py")}
    start=time.monotonic()
    stop=threading.Event()
    mem=[0]
    def sample():
        while not stop.is_set():
            mem[0]=max(mem[0],torch.mps.driver_allocated_memory())
            stop.wait(0.1)
    assert torch.backends.mps.is_available()
    torch.set_num_threads(4)
    watcher=threading.Thread(target=sample,daemon=True)
    watcher.start()
    succeeded=False
    try:
        with torch.no_grad(),sdpa_kernel(SDPBackend.MATH):
            stages(name,command,out,batch)
            torch.mps.synchronize()
        succeeded=True
    finally:
        stop.set()
        watcher.join()
        info=dict(model=name,stage=command,batch=batch,succeeded=succeeded,
            elapsed_s=time.monotonic()-start, peak_metal_bytes=mem[0],
            peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            python=platform.python_version(),macos=platform.mac_ver()[0],
            chip=subprocess.check_output(["sysctl","-n","machdep.cpu.brand_string"],text=True).strip(),
            packages={d.metadata["Name"]:d.version for d in importlib.metadata.distributions() if d.metadata["Name"]},
            prompt_sha256=hashlib.sha256((ROOT/"prompts.jsonl").read_bytes()).hexdigest(),
            model_spec=PINS[name],device="mps",dtype="float32",initial_seed=17,source_sha256=code)
        save(out/f"receipt-{command}-{time.time_ns()}.json",info)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("name",choices=PINS)
    p.add_argument("command",choices=["gate","growth","break"])
    p.add_argument("--batch",type=int,default=10)
    args=p.parse_args()
    run(args.name,args.command,args.batch)
