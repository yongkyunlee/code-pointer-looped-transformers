"""Run one MPS model/precision at a time, retaining every completed attempt."""
import os
import subprocess
import sys
from audit import analyze, DTYPES
from reference import ROOT

def main(models):
    raw=ROOT/"raw"
    for name in models:
        if not (raw/f"cache-{name}.json").exists():
            raise RuntimeError(f"Download and verify {name} first")
        for dtype in (DTYPES if name in ("llama4","regular") else DTYPES[:3]):
            path=raw/f"{name}-{dtype}.jsonl"
            if not path.exists() or analyze(path,name,dtype)["receipt"].get("status")!="complete":
                with (raw/f"{name}-{dtype}.log").open("a") as log:
                    subprocess.run([sys.executable,"-u",str(ROOT/"parity_worker.py"),name,dtype],
                                   env=dict(os.environ,HF_HUB_OFFLINE="1"),stdout=log,stderr=log)
            result=analyze(path,name,dtype)
            print(name,dtype,[(c["arm"],c["depth"],c["matches"],c["observed"]) for c in result["cells"]],
                  result["errors"],flush=True)
            if dtype=="float16" and result["passed"]:
                break

if __name__=="__main__":
    main(sys.argv[1:] or ["ouro","qwen","llama4","regular"])
