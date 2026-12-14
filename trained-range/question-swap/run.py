"""Run one stage on one MPS checkpoint, writing local raw evidence and resource receipts."""
import argparse
from contextlib import ExitStack
from importlib.metadata import version
import json
import os
import platform
import resource
import subprocess
import threading
import time
import traceback
from pathlib import Path

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["gate","measure","parcae-p2"])
    parser.add_argument("model")
    parser.add_argument("--batch",type=int,default=24)
    args=parser.parse_args()
    from adapter import Adapter
    from gates import eligibility,parity,save
    from prepare import BASE,PINS
    import torch
    torch.set_num_threads(4)
    out=BASE/"raw"/args.model
    out.mkdir(parents=True,exist_ok=True)
    receipt_path=out/(args.stage+"-receipt.json")
    if receipt_path.exists() and json.loads(receipt_path.read_text()).get("completed"):
        print("Stage already complete",args.model,args.stage)
        return
    start=time.monotonic()
    memory=[0]
    stop=threading.Event()
    def sample():
        while not stop.wait(.1):memory[0]=max(memory[0],torch.mps.driver_allocated_memory())
    thread=threading.Thread(target=sample,daemon=True)
    thread.start()
    receipt=dict(model=args.model,pin=PINS[args.model],stage=args.stage,batch=args.batch,
                 prereg="6830c65",machine=platform.platform(),chip=subprocess.check_output(["sysctl","-n","machdep.cpu.brand_string"],text=True).strip(),
                 versions={k:version(k) for k in ["torch","transformers","tokenizers","numpy","parcae-lm","huggingface-hub"]},
                 python=platform.python_version(),start_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),completed=False)
    try:
        ad=Adapter(args.model)
        receipt["dtype"]=str(ad.dtype)
        with torch.inference_mode(),ad.math(),ad.precision():
            if args.stage=="gate":
                p=parity(ad)
                save(out/"parity.json",p)
                print("Parity",args.model,p,flush=True)
                if p["native_pass"] and p.get("controls_pass"):eligibility(ad,out,args.batch)
            elif args.stage=="parcae-p2":
                assert args.model=="parcae"
                from parcae_p2 import run
                run(ad,out,args.batch)
            else:
                from measure import measure
                measure(ad,out,args.batch)
        torch.mps.synchronize()
        receipt["completed"]=True
    except Exception:
        receipt["exception"]=traceback.format_exc()
        raise
    finally:
        stop.set()
        thread.join()
        receipt.update(seconds=time.monotonic()-start,peak_driver_bytes=memory[0],peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        save(receipt_path,receipt)
        print(args.model,args.stage,"seconds",round(receipt["seconds"],1),flush=True)
if __name__=="__main__":main()
