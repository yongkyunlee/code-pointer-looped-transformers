"""Separate-process sanity and capacity probes. All inference uses MPS, batch size one."""
import argparse
from contextlib import nullcontext
from attention import fp32_attention
import json
import os
import re
import resource
import subprocess
from threading import Event, Thread
import time
import traceback

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from native import load, forward, generate
from reference import ROOT,PINS

QUESTIONS=[("The capital of France is",r"paris"),("The opposite of hot is",r"cold"),
           ("Two plus two equals",r"(four|4)")]
TEXT="On a clear morning the children walked from the village to the river. "

def swap():
    output=subprocess.check_output(["sysctl","-n","vm.swapusage"],text=True)
    stats=subprocess.check_output(["vm_stat"],text=True)
    return dict(used_mib=float(re.search(r"used\s*=\s*([\d.]+)M",output)[1]),
                pageouts=int(re.search(r"^Pageouts:\s*(\d+)",stats,re.M)[1]),
                swapins=int(re.search(r"^Swapins:\s*(\d+)",stats,re.M)[1]),
                swapouts=int(re.search(r"^Swapouts:\s*(\d+)",stats,re.M)[1]))

def smoke(name, model, tok, record):
    record["prompts"]=[]
    for text,answer in QUESTIONS:
        rendered=text
        if record["mode"]=="chat":
            assert name=="nanbeige"
            body="Complete the sentence with only the missing word or number.\n"+text
            rendered=tok.apply_chat_template([{"role":"user","content":body}],tokenize=False,
                                             add_generation_prompt=True,enable_thinking=False)
            assert rendered.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        ids=tok.encode(rendered,add_special_tokens=False)
        output=generate(name,model,torch.tensor([ids],device="mps"),8,tok.eos_token_id)
        decoded=tok.decode(output,skip_special_tokens=True,clean_up_tokenization_spaces=False)
        record["prompts"].append(dict(prompt=text,rendered=rendered,input_ids=ids,ids=output,text=decoded,
                                      sensible=bool(re.match(r"^[\s\"'“]*(?:"+answer+r")\b",decoded,re.I))))

def capacity(name,model,tok,record,peak):
    tokens=tok.encode(TEXT,add_special_tokens=False)
    ids=torch.tensor([(tokens*64)[:64]],device="mps")
    record["input_ids"]=ids[0].tolist()
    generate(name,model,ids,1)
    torch.mps.synchronize()
    start=time.monotonic()
    record["generated_ids"]=generate(name,model,ids,8)
    torch.mps.synchronize()
    record["decode_seconds"]=time.monotonic()-start
    record["tokens_per_second"]=8/record["decode_seconds"]
    record["inference_peak_driver_bytes"]=max(peak[0],torch.mps.driver_allocated_memory())
    record["inference_peak_rss_bytes"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    record["swap_after_inference"]=swap()
    # Save successful inference even if macOS terminates the backward worker.
    (ROOT/"raw"/f"capacity-{name}.json").write_text(json.dumps(dict(record,status="inference_complete"),indent=2)+"\n")
    if name.startswith("llama") or name in ("huginn","ouro"):
        try:
            model.requires_grad_(True)
            torch.manual_seed(17)
            logits=forward(name,model,ids,backward=True)
            loss=torch.nn.functional.cross_entropy(logits[:,:-1].float().flatten(0,1),ids[:,1:].flatten())
            loss.backward()
            core=model.model.layers[0] if name=="ouro" else model.transformer.core_block[0]
            g=next(p.grad for p in core.parameters() if p.grad is not None)
            norm=torch.linalg.vector_norm(g.float()).item()
            assert 0<norm<float("inf") and torch.isfinite(loss)
            record["backward"]=dict(passed=True,loss=loss.item(),core_gradient_norm=norm)
        except Exception as exc:
            record["backward"]=dict(passed=False,error=repr(exc))
        record["swap_after_backward"]=swap()

def main(mode,name,precision):
    assert torch.backends.mps.is_available() and os.getenv("PYTORCH_ENABLE_MPS_FALLBACK","0")=="0"
    torch.set_num_threads(4)
    torch.manual_seed(17)
    widen = mode in ("smoke","chat") or precision.endswith("-acc32") or name in ("parcae","dory","nanbeige")
    record=dict(attention="fp32_accumulation" if widen else "direct",model=name,revision=PINS[name]["revision"],dtype=precision,mode=mode,
                native_depth=PINS[name]["native_depth"],seed=17,swap_before_load=swap())
    raw=ROOT/"raw"
    path=raw/(f"{mode}-{name}-{precision}.json" if mode in ("smoke","chat") else f"capacity-{name}.json")
    done=Event()
    peak=[0]
    def monitor():
        while not done.wait(0.1):
            peak[0]=max(peak[0],torch.mps.driver_allocated_memory())
    sample=Thread(target=monitor,daemon=True)
    sample.start()
    start=time.monotonic()
    try:
        with sdpa_kernel(SDPBackend.MATH), (fp32_attention() if widen else nullcontext()):
            model,tok=load(name,getattr(torch,precision.split("-")[0]))
            torch.mps.synchronize()
            record.update(load_seconds=time.monotonic()-start,swap_after_load=swap(),
                          parameters=sum(p.numel() for p in model.parameters()))
            if mode=="capacity":
                capacity(name,model,tok,record,peak)
            else:
                smoke(name,model,tok,record)
        record["status"]="complete"
    except Exception as exc:
        record.update(status="error",error=repr(exc))
        traceback.print_exc()
    finally:
        done.set()
        sample.join()
        record.update(elapsed_seconds=time.monotonic()-start,peak_driver_bytes=peak[0],
                      peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        path.write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")
    print(name,precision,record["status"],flush=True)
    return record["status"]=="complete"

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["smoke","chat","capacity"])
    p.add_argument("model",choices=PINS)
    p.add_argument("dtype",choices=["float16","float32","bfloat16","float16-acc32"])
    args=p.parse_args()
    raise SystemExit(0 if main(args.mode,args.model,args.dtype) else 1)
