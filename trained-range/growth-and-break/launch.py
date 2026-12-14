"""Run one offline worker at a time. Worker logs are preserved across retries."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parent
PINS=json.loads((ROOT/"models.json").read_text())
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["growth","break","gate"])
    p.add_argument("names",nargs="+",choices=PINS)
    p.add_argument("--batch",type=int,default=10)
    args=p.parse_args()
    for name in args.names:
        while True:
            commands=subprocess.check_output(["ps","-axo","comm=,args="],text=True).splitlines()
            if not any("finetune-keeps-dial" in line and "python" in line.lower() and " -c " not in line for line in commands):
                break
            print("Waiting for exclusive GPU access",flush=True)
            time.sleep(30)
        out=ROOT/"raw"/name
        out.mkdir(parents=True,exist_ok=True)
        exe=Path.home()/".venvs"/PINS[name]["venv"]/"bin/python"
        with (out/f"{args.stage}-{time.time_ns()}.log").open("w",buffering=1) as f:
            print("Starting",name,args.stage,flush=True)
            rc=subprocess.run([str(exe),"-u",str(ROOT/"worker.py"),name,args.stage,"--batch",str(args.batch)],
                cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,env=dict(os.environ,HF_HUB_OFFLINE="1")).returncode
        if rc:
            raise SystemExit(f"{name} {args.stage} worker exited {rc}; see {out}")
