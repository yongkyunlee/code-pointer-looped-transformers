"""Launch in order, with fresh offline model processes and resumable stage receipts."""
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

from data import MODELS, RAW, ROOT, SEEDS, dump, sha


def run(stage, name, seed=None):
    tag = f"{stage}-{name}" + (f"-{seed}" if seed is not None else "")
    args = [sys.executable,"-u","worker.py",stage,name]
    if seed is not None:
        args += ["--seed",str(seed)]
    receipt = RAW / f"{tag}.json"
    if receipt.exists():
        prev = json.loads(receipt.read_text())
        for filename, expected in prev["sources"].items():
            path = ROOT / filename
            if filename == "worker.py" and stage != "trained" and sha(path) != expected:
                path = RAW / "worker-before-adapter-export.py"
            assert sha(path) == expected
        if stage != "gate":
            assert (RAW / f"{tag}-predictions.jsonl").is_file()
        if stage == "trained":
            assert sha(ROOT / "adapters" / prev["training"]["adapter_file"]) == prev["training"]["adapter_sha256"]
        assert prev.get("gate",{"passed":True})["passed"]
        print("Completed previously", tag, flush=True)
        return
    print("Launching",tag,flush=True)
    with (RAW / f"{tag}.log").open("a") as log:
        proc = subprocess.run(args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    print("Exit", tag, proc.returncode, flush=True)
    if proc.returncode:
        raise SystemExit(proc.returncode)


if __name__ == "__main__":
    os.chdir(ROOT)
    if not (RAW / "host.json").exists():
        dump(RAW / "host.json",dict(machine=platform.machine(), info=subprocess.check_output(
            ["sysctl","hw.model","hw.memsize","machdep.cpu.brand_string","hw.logicalcpu","iogpu.wired_limit_mb"],text=True),
            preregistration=subprocess.check_output(["git","log","-1","--format=%H","--","PREREGISTRATION.md"],text=True).strip(),
            ready=(Path.home()/".venvs/loop-mac/READY").read_text(), start_unix=time.time()))
    for model in MODELS:
        run("gate",model)
    for model in MODELS:
        run("zero",model)
    for seed in SEEDS:
        for model in MODELS:
            run("trained",model,seed)
    print("All measurements complete",flush=True)
