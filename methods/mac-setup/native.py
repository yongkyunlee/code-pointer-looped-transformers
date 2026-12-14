"""Pinned, offline native forwards for the Mac smoke checks and capacity measurements."""
import json
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download, snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerFast

from reference import PINS

def load(name, dtype):
    spec=PINS[name]
    repo,sha=spec["repo"],spec["revision"]
    if name=="parcae":
        from parcae_lm.models.config import RoPESettings
        from parcae_lm.models.parcae.config import ParcaeConfig
        with open(hf_hub_download(repo,"config.json",revision=sha,local_files_only=True)) as f:
            config=json.load(f)
        assert config.pop("_class_name")=="ParcaeConfig"
        config["rope_settings"]=RoPESettings(**config["rope_settings"])
        config["skip_initialization"]=True
        model=ParcaeConfig(**config).construct_model()
        path=hf_hub_download(repo,"pytorch_model.bin",revision=sha,local_files_only=True)
        state=torch.load(path,map_location="cpu",weights_only=True,mmap=True)
        model.load_state_dict(state,strict=True)
        del state
        model.to(device="mps",dtype=dtype)
        token=spec["tokenizer"]
        file=hf_hub_download(token["repo"],"tokenizer.json",revision=token["revision"],local_files_only=True)
        tokenizer=PreTrainedTokenizerFast(tokenizer_file=file)
    else:
        trusted=name in ("ouro","huginn","nanbeige") or name.startswith("llama")
        kwargs=dict(revision=sha,code_revision=sha,trust_remote_code=trusted,local_files_only=True)
        if name=="dory":
            # Transformers 5 no longer retains _commit_hash on DoryConfig.
            snapshot=Path(snapshot_download(repo,revision=sha,local_files_only=True))
            assert snapshot.name==sha
            repo=str(snapshot)
        tokenizer=AutoTokenizer.from_pretrained(repo,use_fast=name!="nanbeige",**kwargs)
        kwargs["attn_implementation"]="eager" if name=="ouro" or name=="nanbeige" and dtype==torch.float32 else "sdpa"
        if name.startswith("llama") or name=="huginn":
            del kwargs["attn_implementation"]
        kwargs["dtype" if name=="dory" else "torch_dtype"]=dtype
        model=AutoModelForCausalLM.from_pretrained(repo,device_map={"":"mps"},
                                                    use_safetensors=True,**kwargs)
        if name!="dory":
            assert model.config._commit_hash==sha
    weight=next(model.parameters())
    assert weight.device.type=="mps" and weight.dtype==dtype, (weight.device,weight.dtype,dtype)
    return model.eval(),tokenizer

def forward(name,model,ids,*,backward=False):
    d=PINS[name]["native_depth"]
    if name=="parcae":
        return model(ids,num_steps_pair=(d,0),return_logits=True)["logits"]
    kwargs=dict(use_cache=False)
    if name.startswith("llama") or name=="huginn":
        kwargs["num_steps"]=(0,d) if backward else d
    elif name=="ouro":
        kwargs["exit_at_step"]=d-1
    return model(ids,**kwargs).logits

def generate(name,model,ids,n,eos=None):
    current=ids
    output=[]
    with torch.inference_mode():
        for _ in range(n):
            torch.mps.manual_seed(17)
            logits=forward(name,model,current)[:,-1].float()
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Nonfinite native logits")
            token=logits.argmax(-1,keepdim=True)
            value=token.item()
            output.append(value)
            if value==eos: break
            current=torch.cat((current,token),dim=1)
    return output
