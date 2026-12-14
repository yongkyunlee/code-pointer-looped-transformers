"""M8 measurements on the Mac GPU. Each invocation loads only one checkpoint."""
import argparse
from contextlib import ExitStack
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
from threading import Event, Thread
import time
import traceback

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoModelForCausalLM, AutoTokenizer

from stimuli import CLASS, ROOT, SEED, digest, distance, form

PINS = {
    "ouro": ("ByteDance/Ouro-1.4B", "574fa66cb8bf5abdc979642d01cf2b79b16bfab1"),
    "qwen": ("Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323"),
}
ORDER_HASH = "01f6d36a22d5efd7c70416f40f4b7f433aadd8ebfa5640299b42a83ba04f01ae"
RAW = ROOT / "raw"
BATCH_PAIRS = 8


def save_json(path, obj):
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n")
    temp.replace(path)


def committed(file):
    data = subprocess.check_output(["git", "show", f"HEAD:experiments/loop-transformer/typo-repair/{file}"])
    return hashlib.sha256(data).hexdigest() == digest(ROOT/file)


def encoded(tok, variant):
    text, lo, hi = (variant[k] for k in ("text","start","end"))
    assert text[lo:hi] == variant["word"]
    result = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    offsets = result.offset_mapping
    overlap = [i for i,(a,b) in enumerate(offsets) if a < hi and b > lo]
    assert overlap and offsets[overlap[-1]][1] == hi
    assert offsets[overlap[0]][0] <= lo and offsets[overlap[0]][1] > lo
    assert tok.decode(result.input_ids[overlap[0]:overlap[-1]+1]).lstrip(" ") == variant["word"]
    return dict(ids=result.input_ids, target=overlap[-1], pieces=len(overlap))


def corpus_check(data, tok):
    test = data["test"]
    assert len(test)==400 and len(data["calibration"])==80
    for i, r in enumerate(test):
        assert r["id"] == f"t{i:03}" and r["block"] == i//2
        a, b = r["clean"], r["typo"]
        assert a["text"][:a["start"]] == b["text"][:b["start"]]
        assert a["text"][a["end"]:] == b["text"][b["end"]:]
        assert distance(a["word"],b["word"]) == r["edits"] == len(r["operations"])
        assert r["yes"] == a["text"].split("\n")[1].endswith(" "+CLASS[a["word"]]+"?")
        foil = test[i^1]["clean"]
        assert a["text"][:a["start"]] == foil["text"][:foil["start"]]
        assert a["text"][a["end"]:] == foil["text"][foil["end"]:] and r["yes"] != test[i^1]["yes"]
        for v in (a,b):
            encoded(tok,v)
    for r in data["calibration"]:
        assert r["clean"]["word"] == r["other"]["word"]
        for k in ("clean","other"):
            encoded(tok,r[k])
    for s in (" Yes"," No"):
        ids = tok.encode(s,add_special_tokens=False)
        assert len(ids)==1 and tok.encode("Answer:"+s,add_special_tokens=False)==tok.encode("Answer:",add_special_tokens=False)+ids


class Probe:
    def __init__(self, name):
        self.name = name
        repo, rev = PINS[name]
        kw = dict(revision=rev, code_revision=rev, local_files_only=True)
        self.tok = AutoTokenizer.from_pretrained(repo, **kw)
        self.model = AutoModelForCausalLM.from_pretrained(
            repo, trust_remote_code=name=="ouro", use_safetensors=True, torch_dtype=torch.float16,
            device_map={"":"mps"}, attn_implementation="eager" if name=="ouro" else "sdpa", **kw
        ).eval().requires_grad_(False)
        assert self.model.config._commit_hash == rev
        self.backbone = self.model.model
        assert len(self.backbone.layers) == (24 if name=="ouro" else 28)
        self.answers = [self.tok.encode(s,add_special_tokens=False)[0] for s in (" Yes"," No")]
        self.stride = 24 if name=="ouro" else 7

    def trace(self, examples, loops=8, gate=False):
        n = len(examples)
        final = [len(e["ids"])-1 for e in examples]
        width = max(final)+1
        ids = torch.tensor([e["ids"]+[0]*(width-len(e["ids"])) for e in examples],device="mps")
        rows = torch.arange(n,device="mps")
        targets = torch.tensor([e["target"] for e in examples],device="mps")
        ends = torch.tensor(final,device="mps")
        words, boundaries, order = [], [], []
        if self.name == "ouro":
            self.backbone.total_ut_steps = loops
        def hook(i):
            def capture(module, args, output):
                order.append(i)
                words.append(output[rows,targets])
                if len(order)%self.stride==0:
                    boundaries.append(output[rows,ends])
            return capture
        kwargs = dict(input_ids=ids,use_cache=False)
        keep = sorted(set(final))
        if gate:
            native_args = dict(logits_to_keep=torch.tensor(keep,device="mps"))
            if self.name=="ouro":
                native_args["exit_at_step"] = loops-1
            reference = self.model(**kwargs,**native_args).logits
        with ExitStack() as hooks:
            for i, layer in enumerate(self.backbone.layers):
                hooks.callback(layer.register_forward_hook(hook(i)).remove)
            if gate:
                observed = self.model(**kwargs,**native_args).logits
            else:
                self.backbone(**kwargs)
        expected = list(range(len(self.backbone.layers))) * (loops if self.name=="ouro" else 1)
        assert order == expected
        states = torch.stack(words,dim=1).cpu().numpy()
        # Project every exit through the complete vocabulary for the unrestricted top token.
        logits = self.model.lm_head(self.backbone.norm(torch.stack(boundaries,dim=1)))
        chosen = logits[:,:,self.answers].float().cpu().numpy()
        top = logits.argmax(-1).cpu().numpy()
        assert np.isfinite(states).all() and np.isfinite(chosen).all()
        if gate:
            ref = reference[rows,torch.tensor([keep.index(i) for i in final],device="mps")].float()
            out = logits[:,-1].float()
            return dict(visits=len(order),hooked_logits_identical=torch.equal(observed,reference),
                        projection_top1_identical=torch.equal(out.argmax(-1),ref.argmax(-1)),
                        max_projection_error=(out-ref).abs().max().item(),
                        finite=bool(torch.isfinite(ref).all() and torch.isfinite(out).all()),
                        input_lengths=[len(e["ids"]) for e in examples], word_indices=[e["target"] for e in examples])
        return states, chosen, top


def cosine(a, b, mean):
    x = a.astype(np.float32)-mean
    y = b.astype(np.float32)-mean
    denom = np.linalg.norm(x,axis=-1)*np.linalg.norm(y,axis=-1)
    assert np.isfinite(denom).all() and np.all(denom > 0)
    return (x*y).sum(axis=-1)/denom


def batches(probe, rows, second):
    for start in range(0,len(rows),BATCH_PAIRS):
        chunk = rows[start:start+BATCH_PAIRS]
        examples = [encoded(probe.tok,r[k]) for r in chunk for k in ("clean",second)]
        states, scores, top = probe.trace(examples)
        yield start, examples, states, scores, top


def gate(probe, data):
    corpus_check(data, probe.tok)
    variants = [form("June found the {} upstairs.", s, "Is the item a tool?") for s in ("wrench","wrrnceh")]
    rows = [encoded(probe.tok,v) for v in variants]
    checks = [probe.trace(rows,loops=k,gate=True) for k in ([1,4,8] if probe.name=="ouro" else [1])]
    passed = all(c["hooked_logits_identical"] and c["projection_top1_identical"]
                 and c["finite"] and c["max_projection_error"] <= 0.05 for c in checks)
    obj = dict(passed=passed, pilot=variants, checks=checks, answer_ids=probe.answers,
               n_test=400,n_calibration=80)
    save_json(RAW/f"{probe.name}-gate.json",obj)
    print(json.dumps(obj),flush=True)
    if not passed:
        raise ValueError("Preregistered gate failed")


def calibration(probe, data):
    chunks = [states for _,_,states,_,_ in batches(probe,data["calibration"],"other")]
    states = np.concatenate(chunks)
    mean = states.mean(axis=0,dtype=np.float64).astype(np.float32)
    sims = cosine(states[::2],states[1::2],mean)
    native = np.arange(1,5)*probe.stride-1
    threshold = np.quantile(sims[:,native].astype(np.float64),0.10)
    path = RAW/f"{probe.name}-calibration.npz"
    np.savez_compressed(path,mean=mean,similarity=sims)
    obj = dict(threshold=float(threshold),calibration_sha256=digest(path),passes=(native+1).tolist(),
               prompts_sha256=ORDER_HASH,observations=320)
    save_json(RAW/f"{probe.name}-threshold.json",obj)
    print(json.dumps(obj),flush=True)


def test(probe, data):
    for name in PINS:
        receipt = json.loads((RAW/f"{name}-threshold.json").read_text())
        assert receipt["calibration_sha256"]==digest(RAW/f"{name}-calibration.npz")
    mean = np.load(RAW/f"{probe.name}-calibration.npz")["mean"]
    metrics = {k:[] for k in ("similarity","foil","logits","top_ids","last_ids","pieces","positions","lengths")}
    for start, examples, states, logits, top in batches(probe,data["test"],"typo"):
        clean, typo = states[::2], states[1::2]
        metrics["similarity"].append(cosine(clean,typo,mean))
        metrics["foil"].append(cosine(clean[np.arange(len(clean))^1],typo,mean))
        metrics["logits"].append(logits.reshape(len(clean),2,*logits.shape[1:]))
        metrics["top_ids"].append(top.reshape(len(clean),2,-1))
        for dest, vals in [("last_ids",[e["ids"][e["target"]] for e in examples]),
                           ("pieces",[e["pieces"] for e in examples]),
                           ("positions",[e["target"] for e in examples]),
                           ("lengths",[len(e["ids"]) for e in examples])]:
            metrics[dest].append(np.array(vals).reshape(-1,2))
        if start % 40 == 0:
            print(f"{probe.name} test {start+len(clean)}/400",flush=True)
    np.savez_compressed(RAW/f"{probe.name}-test.npz",**{k:np.concatenate(v) for k,v in metrics.items()})


def run(name, phase):
    assert digest(ROOT/"prompts.json")==ORDER_HASH and committed("PREREGISTRATION.md")
    assert torch.backends.mps.is_available() and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK","0")=="0"
    if phase!="gate":
        for model in PINS:
            assert json.loads((RAW/f"{model}-gate.json").read_text())["passed"]
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    data = json.loads((ROOT/"prompts.json").read_text())
    RAW.mkdir(exist_ok=True)
    start = time.monotonic()
    stop = Event()
    peak = [0]
    def sample():
        while not stop.wait(.10):
            peak[0] = max(peak[0],torch.mps.driver_allocated_memory())
    thread = Thread(target=sample,daemon=True)
    thread.start()
    record = dict(model=name,repo=PINS[name][0],revision=PINS[name][1],phase=phase,
                  hardware=subprocess.check_output(["sysctl","-n","machdep.cpu.brand_string"],text=True).strip(),
                  memory_bytes=int(subprocess.check_output(["sysctl","-n","hw.memsize"])),os=platform.platform(),
                  python=platform.python_version(),packages={p:importlib.metadata.version(p) for p in
                      ["torch","transformers","numpy","accelerate","safetensors","tokenizers","matplotlib"]},
                  source_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                  runner_sha256=digest(__file__),seed=SEED,prompt_sha256=ORDER_HASH,device="mps",dtype="float16",
                  utc_start=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()))
    try:
        with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH):
            probe = Probe(name)
            record["load_seconds"]=time.monotonic()-start
            {"gate":gate,"calibration":calibration,"test":test}[phase](probe,data)
            torch.mps.synchronize()
            record["complete"]=True
    except Exception:
        record.update(complete=False,error=traceback.format_exc())
        raise
    finally:
        stop.set()
        thread.join()
        record.update(seconds=time.monotonic()-start,peak_driver_bytes=peak[0],
                      peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        save_json(RAW/f"{name}-{phase}-receipt.json",record)
        print(f"{name} {phase} {record['seconds']:.1f}s, peak Metal {peak[0]/2**30:.2f} GiB",flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("model",choices=PINS)
    p.add_argument("phase",choices=["gate","calibration","test"])
    args=p.parse_args()
    run(args.model,args.phase)

