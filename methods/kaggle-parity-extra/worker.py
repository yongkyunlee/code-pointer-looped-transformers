"""Native no-cache M0 inference with lossless MPS initial-state replay on CUDA."""
import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
from hashlib import sha256
import importlib.metadata as md
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import threading
import time
from unittest.mock import patch

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from huggingface_hub import hf_hub_download, snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerFast

HERE = Path(__file__).resolve().parent
SPECS = json.loads((HERE / "models.json").read_text())
MANIFEST = HERE / "prompts.json"
HASH = "c82e1b5d50c5b87241f9217d43f67ea8febb8f8ce1193ef8b55fb6fdfa844467"


def save(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(path)


def load_model(name, spec, mac):
    device = "mps" if mac else "cuda:0"
    repo, rev = spec["repo"], spec["revision"]
    if name == "parcae":
        from parcae_lm.models.config import RoPESettings
        from parcae_lm.models.parcae.config import ParcaeConfig
        parcae_url = json.loads(md.distribution("parcae-lm").read_text("direct_url.json"))
        assert parcae_url["vcs_info"]["commit_id"] == "0425c34129553f10484b9be38036ce8e9b121d09"
        def file(r, v, f):
            return hf_hub_download(r, f, revision=v, local_files_only=mac)
        config = json.loads(Path(file(repo, rev, "config.json")).read_text())
        assert config.pop("_class_name") == "ParcaeConfig"
        config["rope_settings"] = RoPESettings(**config["rope_settings"])
        config["skip_initialization"] = True
        model = ParcaeConfig(**config).construct_model()
        state = torch.load(file(repo, rev, "pytorch_model.bin"), map_location="cpu", weights_only=True, mmap=True)
        model.load_state_dict(state, strict=True)
        del state
        model.to(device=device, dtype=torch.float32)
        token = spec["tokenizer"]
        tok = PreTrainedTokenizerFast(tokenizer_file=file(token["repo"], token["revision"], "tokenizer.json"))
    else:
        kwargs = dict(revision=rev, code_revision=rev, local_files_only=mac, trust_remote_code=name!="dory")
        if name == "dory":
            repo = snapshot_download(repo, revision=rev, local_files_only=mac,
                                     allow_patterns=["*.json","*.safetensors","*.model","*.jinja","*.txt"])
            assert Path(repo).name == rev
        tok = AutoTokenizer.from_pretrained(repo, use_fast=name!="nanbeige", **kwargs)
        if name != "huginn":
            kwargs["attn_implementation"] = "eager" if name=="nanbeige" else "sdpa"
        kwargs["dtype" if name=="dory" else "torch_dtype"] = torch.float32
        placement = {"": device}
        if not mac and name in ("nanbeige","dory"):
            # Keep tied embeddings together and Dory's recurrent residual/normalization on card zero.
            from transformers import AutoConfig
            cfg = AutoConfig.from_pretrained(repo, **{k:v for k,v in kwargs.items()
                                                     if k in ("revision","code_revision","trust_remote_code","local_files_only")})
            placement = {"model.embed_tokens":0,"model.norm":0,"lm_head":0}
            if name=="dory":
                placement["model.rotary_emb"] = 0
            placement.update({f"model.layers.{i}":int(i >= cfg.num_hidden_layers//2)
                              for i in range(cfg.num_hidden_layers)})
        if not mac and name=="huginn":
            # The final tied-weight load needed 1.29 GiB beyond the resident 13.28 GiB.
            # Keep the repeated core on card zero and place prelude and coda on card one.
            placement = {"transformer.wte":0,"transformer.prelude":1,"transformer.core_block":0,
                         "transformer.adapter":0,"transformer.coda":1,"transformer.ln_f":0,
                         "lm_head":0,"freqs_cis":0}
        model = AutoModelForCausalLM.from_pretrained(repo, use_safetensors=True, device_map=placement, **kwargs)
        if name!="dory":
            assert model.config._commit_hash == rev
    assert all(p.dtype==torch.float32 and p.device.type==("mps" if mac else "cuda") for p in model.parameters())
    return model.eval().requires_grad_(False), tok


def tokenize(tok, row):
    text = row["text"]
    if row["style"] in ("chat","growth-chat"):
        if row["style"] == "chat":
            text = "Complete the sentence with only the missing word or number.\n" + text
        text = tok.apply_chat_template([{"role":"user","content":text}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
    return tok.encode(text, add_special_tokens=False)


class States:
    def __init__(self, name, model, mac, rows, folder, fallback):
        self.model, self.name, self.mac, self.fallback = model, name, mac, fallback
        self.bank = {}
        if name not in ("huginn","parcae") or fallback:
            return
        path = folder / (name+".npz")
        if mac:
            sizes = {}
            for r in rows:
                for step in range(8):
                    width = len(r["input_ids"]) + step
                    key, shape = self.key(r, width)
                    sizes[key] = (r["seed"], shape, max(width, sizes.get(key,(0,0,0))[2]))
            for key,(seed,shape,width) in sizes.items():
                state = self.draw(seed, shape, "mps")
                self.bank[key] = state[:, :width].contiguous().cpu().numpy().copy()
            folder.mkdir(exist_ok=True, parents=True)
            np.savez_compressed(path, **self.bank)
        else:
            with np.load(path, allow_pickle=False) as z:
                self.bank = {k:z[k] for k in z}

    def key(self,row,width):
        shape = width if row["group"].startswith("M0") else 512
        return f"s{row['seed']}-n{shape}", shape

    def draw(self,seed,shape,device):
        if device=="mps":
            torch.mps.manual_seed(seed)
        else:
            torch.cuda.manual_seed_all(seed)
        return self.model.initialize_state(torch.empty((1,shape,self.model.config.n_embd),
                                                       dtype=torch.float32,device=device))

    def get(self,r,width,device):
        key,shape = self.key(r,width)
        if self.fallback:
            return self.draw(r["seed"],shape,device)[:, :width].contiguous()
        a = np.ascontiguousarray(self.bank[key][:,:width])
        return torch.from_numpy(a).to(device)


def measure(args, out, meta):
    name, mac = args.model, args.backend=="mac"
    device = "mps" if mac else "cuda:0"
    spec = SPECS[name]
    if mac:
        assert torch.backends.mps.is_available() and not int(os.getenv("PYTORCH_ENABLE_MPS_FALLBACK","0"))
        hardware = subprocess.check_output(["sysctl","-n","machdep.cpu.brand_string"],text=True).strip()
    else:
        assert torch.cuda.device_count()==2 and all("T4" in torch.cuda.get_device_name(i) for i in range(2))
        hardware = [torch.cuda.get_device_name(i) for i in range(2)]
        torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(4)
    required = json.loads((HERE/"packages.json").read_text())[name]
    for dep in required:
        if "==" in dep:
            package,version = dep.split("==")
            assert md.version(package).split("+")[0]==version,(package,md.version(package),version)
    model,tok = load_model(name,spec,mac)
    backend = torch.mps if mac else torch.cuda
    backend.synchronize()
    backend.empty_cache()
    placement = Counter()
    for p in model.parameters():
        placement[str(p.device)] += p.numel()
    meta.update(hardware=hardware, device_map=getattr(model,"hf_device_map",{"":device}),
                parameters_by_device=dict(placement), cuda=torch.version.cuda, load_seconds=time.monotonic()-args.start,
                torch=torch.__version__, transformers=md.version("transformers"), tokenizer_eos=tok.eos_token_id,
                generator_device=(device if args.fallback or mac else "mps (replayed)") if name in ("parcae","huginn") else None)
    assert sha256(MANIFEST.read_bytes()).hexdigest()==HASH
    rows = json.loads(MANIFEST.read_text())[name]
    refs = json.loads((HERE/"archive-references.json").read_text())
    for r in rows:
        r["input_ids"] = tokenize(tok,r)
        ref = refs.get(name+"/"+r["id"],{})
        assert ref.get("input_ids",r["input_ids"])==r["input_ids"],r["id"]
    states = States(name,model,mac,rows,args.states,args.fallback)
    if args.fallback:
        assert name=="huginn"
        rows = [dict(r, id=f"{r['id']}@{offset}", seed=r["seed"]+offset)
                for r in rows for offset in range(8)]
    # Avoid padding, keep M0 singleton shapes. Bound batch size on both machines.
    groups = defaultdict(list)
    for r in rows:
        groups[(len(r["input_ids"]),r["id"] if r["group"].startswith("M0") else "")].append(r)
    logit_dir = out/"logits"
    logit_dir.mkdir(exist_ok=True)
    batch_size = 4
    with (out/"rows.jsonl").open("w") as f:
        for part in groups.values():
            for start in range(0,len(part),batch_size):
                batch = part[start:start+batch_size]
                for r in batch:
                    r.update(ids=[],state_sha256=[])
                for step in range(1 if args.fallback else 8):
                    active = [r for r in batch if not r["ids"] or r["ids"][-1]!=tok.eos_token_id]
                    if not active:
                        break
                    inp = torch.tensor([r["input_ids"]+r["ids"] for r in active], device=device)
                    init = None
                    if name in ("huginn","parcae"):
                        tensors = [states.get(r,inp.shape[1],device) for r in active]
                        for r,t in zip(active,tensors):
                            r["state_sha256"].append(sha256(t.cpu().numpy().tobytes()).hexdigest())
                        init = torch.cat(tensors)
                    if name=="parcae":
                        with patch.object(model,"initialize_state",return_value=init):
                            logits = model(inp,num_steps_pair=(spec["native_depth"],0),return_logits=True)["logits"]
                    else:
                        kw = dict(input_states=init, num_steps=32) if name=="huginn" else {}
                        logits = model(inp,use_cache=False,**kw).logits
                    last = logits[:,-1].float().contiguous().cpu().numpy()
                    del logits
                    if not np.isfinite(last).all():
                        raise FloatingPointError(f"Nonfinite logits on {[r['id'] for r in active]} step {step}")
                    for r,vec in zip(active,last,strict=True):
                        if step==0:
                            np.save(logit_dir/(r["id"]+".npy"),vec,allow_pickle=False)
                        r["ids"].append(int(vec.argmax()))
                for r in batch:
                    r["completion"] = tok.decode(r["ids"],skip_special_tokens=True,clean_up_tokenization_spaces=False)
                    r["stop"] = "eos" if r["ids"][-1]==tok.eos_token_id else ("top1" if args.fallback else "limit")
                    print(json.dumps(r,ensure_ascii=False),file=f)
                f.flush()
            print(name, "finished", part[-1]["id"],flush=True)
    backend.synchronize()
    if not mac:
        meta["peak_cuda_allocated_bytes"] = [torch.cuda.max_memory_allocated(i) for i in range(2)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("backend", choices=["mac","kaggle"])
    parser.add_argument("model", choices=SPECS)
    parser.add_argument("output", type=Path)
    parser.add_argument("--states", type=Path,default=HERE/"states")
    parser.add_argument("--fallback", action="store_true")
    args = parser.parse_args()
    args.start = time.monotonic()
    out = args.output/args.backend/(args.model+("-seeds" if args.fallback else ""))
    out.mkdir(parents=True,exist_ok=True)
    meta = dict(model=args.model, revision=SPECS[args.model]["revision"], dtype="float32",
                python=platform.python_version(), system=platform.platform(), prompt_sha256=HASH,
                native_depth=SPECS[args.model]["native_depth"], device=args.backend,
                packages=sorted(f"{d.metadata['Name']}=={d.version}" for d in md.distributions()),
                status="error")
    peak=[0]
    stop=threading.Event()
    def sample():
        while not stop.wait(.1):
            if args.backend=="mac":
                peak[0]=max(peak[0],torch.mps.driver_allocated_memory())
    thread=threading.Thread(target=sample,daemon=True)
    thread.start()
    try:
        with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH):
            measure(args,out,meta)
        meta["status"]="complete"
    finally:
        stop.set()
        thread.join()
        meta.update(seconds=time.monotonic()-args.start,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                    *(1 if platform.system()=="Darwin" else 1024))
        if args.backend=="mac":
            meta["peak_driver_bytes"]=peak[0]
        save(out/"receipt.json",meta)


if __name__=="__main__":
    main()
