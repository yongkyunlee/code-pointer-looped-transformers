"""Replay the archived greedy workers on MPS. Write observations before comparing them."""
import argparse
from contextlib import nullcontext
from attention import fp32_attention
from collections import defaultdict
import json
import os
import platform
import resource
from threading import Event, Thread
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoModelForCausalLM, AutoTokenizer
import transformers

import decoding
import grid_adapter
import reference
import sibling_adapter

RAW = reference.ROOT / "raw"

def grid_run(name, dtype, emit):
    spec = reference.PINS[name]
    args = dict(revision=spec["revision"], code_revision=spec["revision"], local_files_only=True)
    tok = AutoTokenizer.from_pretrained(spec["repo"], **args)
    model = AutoModelForCausalLM.from_pretrained(spec["repo"], trust_remote_code=name=="ouro",
                use_safetensors=True, torch_dtype=dtype, device_map={"":"mps"},
                attn_implementation="eager" if name=="ouro" else "sdpa", **args)
    assert model.config._commit_hash == spec["revision"]
    engine = grid_adapter.Adapter(name, model, tok)
    emit(dict(kind="control", **engine.validate()))
    prompts, _ = reference.grid(name)
    sequences = [tok.encode(r["text"], add_special_tokens=False) for r in prompts]
    assert sequences == [r["token_ids"] for r in prompts] and len(prompts)==20
    seeds = [17+1_000_003*i for i in range(len(prompts))]
    for arm in (["plain","damped"] if name=="qwen" else ["plain"]):
        damped = arm=="damped"
        for depth, _, logits in engine.sweep(sequences, seeds, [1,4,8,16], damped=damped):
            decoding.finite(logits, len(prompts))
            values = logits.float().topk(2).values
            margins = (values[:,0]-values[:,1]).tolist()
            first = logits.argmax(-1).tolist()
            generated = decoding.continuations(engine,sequences,seeds,depth,damped,first)
            for r, ids, margin, (output, text, stop) in zip(prompts,sequences,margins,generated,strict=True):
                emit(dict(kind="completion", source="00zi", id=r["prompt_id"], depth=depth,
                          arm=arm, input_ids=ids, generated_ids=output, text=text, stop=stop, margin=margin))
            print(name,arm,depth,flush=True)

def grouped(rows, tokenizer):
    groups = defaultdict(list)
    for row in rows:
        assert tokenizer.encode(row["text"],add_special_tokens=False)==row["input_ids"]
        groups[row["seed"],len(row["input_ids"])].append(row)
    return groups

def sibling_run(name, dtype, emit):
    spec = sibling_adapter.MODELS[name]
    assert spec["sha"] == reference.PINS[name]["revision"]
    tok = AutoTokenizer.from_pretrained(spec["repo"], revision=spec["sha"], local_files_only=True)
    model = sibling_adapter._model(spec,"mps",dtype)
    engine = sibling_adapter.Adapter(spec,model,tok,torch.device("mps"))
    prompts, baseline = reference.siblings(name)
    control = dict(input_ids=tok.encode("Last digit of 17 + 28 =5. Last digit of 33 + 37 =", add_special_tokens=False), seed=101)
    ids = torch.tensor([control["input_ids"]],device="mps")
    state = engine._state(ids, control["seed"])
    for depth, logits in engine.sweep(ids, {1,spec["anchor"]}, control["seed"]):
        native = engine._native(model,ids,state,depth)
        err = (native-logits).abs().max().item()
        equal = torch.equal(native.argmax(-1),logits.argmax(-1))
        emit(dict(kind="control",depth=depth,native_top1_matches=equal,native_max_abs_error=err))
        assert equal and torch.isfinite(native).all()
    groups = decoding.prepare(prompts,tok)
    for length, group in sorted(groups.items()):
        for start in range(0,len(group),16):
            for row in decoding.generate(engine,group[start:start+16],[1,8,32]):
                ref = baseline[row["depth"],row["id"]]
                assert row["input_ids"]==ref["input_ids"] and row["digit_ids"]==ref["digit_ids"]
                row["prompt_source"] = row.pop("source")
                emit(dict(kind="completion",source="00zv",arm="plain",**row))
        print(name,"length",length,flush=True)
    if name=="llama4":
        for _, group in sorted(grouped(reference.native_digits(),tok).items()):
            for start in range(0,len(group),16):
                batch = group[start:start+16]
                _, logits = next(engine.sweep([r["input_ids"] for r in batch],[4],batch[0]["seed"]))
                decoding.finite(logits,len(batch))
                for logit,row in zip(logits,batch,strict=True):
                    emit(dict(kind="digit",source="00zm",arm="plain",id=row["id"],depth=4,
                              seed=row["seed"],input_ids=row["input_ids"],digit_ids=row["digit_ids"],
                              digit_logits=logit[row["digit_ids"]].tolist()))

def run(name, precision):
    assert torch.backends.mps.is_available() and os.getenv("PYTORCH_ENABLE_MPS_FALLBACK","0")=="0"
    torch.set_num_threads(4)
    torch.manual_seed(17)
    torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(False)
    start = time.monotonic()
    peak = [0]
    done = Event()
    def monitor():
        while not done.wait(0.1):
            peak[0] = max(peak[0],torch.mps.driver_allocated_memory())
    sample = Thread(target=monitor,daemon=True)
    sample.start()
    target = RAW/f"{name}-{precision}.jsonl"
    with target.open("w",buffering=1) as f:
        def emit(row):
            f.write(json.dumps(row,allow_nan=False)+"\n")
        try:
            with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH), (fp32_attention() if precision=="float16-acc32" else nullcontext()):
                worker = grid_run if name in ("ouro","qwen") else sibling_run
                worker(name,getattr(torch,precision.split("-")[0]),emit)
                torch.mps.synchronize()
            status = "complete"
        except Exception as e:
            emit(dict(kind="error",error=repr(e)))
            status = "error"
            raise
        finally:
            done.set()
            sample.join()
            emit(dict(kind="receipt",status=status,model=name,revision=reference.PINS[name]["revision"],
                      dtype=precision,weight_dtype=precision.split("-")[0],attention="float32" if precision.endswith("-acc32") else "direct",device="mps",python=platform.python_version(),torch=str(torch.__version__),
                      transformers=transformers.__version__,seconds=time.monotonic()-start,
                      peak_driver_bytes=peak[0],peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("model",choices=["ouro","qwen","regular","llama4"])
    p.add_argument("precision",choices=["float16","float32","bfloat16","float16-acc32"])
    args=p.parse_args()
    run(args.model,args.precision)
