"""Run native checks with the model's own Python environment, one process at a time."""
import argparse
import os
from pathlib import Path
import subprocess
from audit import build
from reference import PINS,ROOT

def main(mode,names):
    raw=ROOT/"raw"
    if mode=="capacity":
        parity,summary=build(raw)
        if not summary["gate_passed"]:
            raise SystemExit("Capacity is held at the parity gate.")
    for name in names:
        if not (raw/f"cache-{name}.json").exists():
            raise SystemExit(f"Download and verify {name} first.")
        python=Path.home()/".venvs"/PINS[name]["venv"]/"bin/python"
        if mode in ("smoke","chat"):
            dtypes=["float16","float32"]
        else:
            chosen=parity["selected_dtype"].get(name)
            dtypes=[chosen or (parity["selected_dtype"]["llama4"] if name.startswith("llama") else "float16")]
        for dtype in dtypes:
            log=raw/f"{mode}-{name}-{dtype}.log"
            with log.open("a") as f:
                status=subprocess.run([str(python),"-u",str(ROOT/"check_native.py"),mode,name,dtype],
                                      env=dict(os.environ,HF_HUB_OFFLINE="1"),stdout=f,stderr=f)
            print(name,dtype,status.returncode,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["smoke","chat","capacity"])
    p.add_argument("models",nargs="*")
    args=p.parse_args()
    main(args.mode,args.models or (["parcae","dory","nanbeige"] if args.mode=="smoke" else ["nanbeige"] if args.mode=="chat" else list(PINS)))
