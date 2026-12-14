"""M11 replay adapted from question-swap/adapter.py at bc9119982be06a6efffba73ddcfa3ae0f2d4afe4."""
import os
os.environ["HF_HUB_OFFLINE"]="1"
os.environ["TOKENIZERS_PARALLELISM"]="false"
from contextlib import contextmanager
from threading import Event, Thread
import time
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoModelForCausalLM
from transformers.masking_utils import create_causal_mask
from generate import PINS, tokenizer

class Regular:
    def __init__(self):
        name="regular"
        p=PINS[name]
        self.tok=tokenizer(name)
        self.m=AutoModelForCausalLM.from_pretrained(p["repo"],revision=p["revision"],local_files_only=True,
            use_safetensors=True,torch_dtype=torch.float32,device_map={"":"mps"},attn_implementation="sdpa").eval().requires_grad_(False)
        assert self.m.config._commit_hash==p["revision"] and all(w.dtype==torch.float32 for w in self.m.parameters())
        self.st=self.m.model
        self.layers=self.st.layers
    def ids(self,text):
        return self.tok.encode(text,add_special_tokens=False).ids
    def native(self,ids):
        return self.m(ids,use_cache=False,logits_to_keep=1).logits[:,-1]
    def context(self,ids):
        h=self.st.embed_tokens(ids)
        pos=torch.arange(ids.shape[1],device=ids.device)
        mask=create_causal_mask(config=self.m.config,input_embeds=h,attention_mask=None,
            cache_position=pos,past_key_values=None,position_ids=pos[None])
        return h,dict(attention_mask=mask,cache_position=pos,use_cache=False,position_ids=pos[None],
                      position_embeddings=self.st.rotary_emb(h,pos[None]))
    def replay(self,ids,record=None,patch=None,site=7,subject=slice(1,2)):
        h,ctx=self.context(ids)
        for i,layer in enumerate(self.layers):
            h=layer(h,**ctx)
            if record is not None and i==site:
                record.append(h[:,subject].clone())
            if patch is not None and i==site:
                h=h.clone()
                h[:,subject]=patch
        return self.m.lm_head(self.st.norm(h)[:,-1].contiguous())

@contextmanager
def meter(stats):
    start=time.monotonic()
    stop=Event()
    stats["peak_metal_driver_bytes"]=0
    def sample():
        stats["peak_metal_driver_bytes"]=max(stats["peak_metal_driver_bytes"],torch.mps.driver_allocated_memory())
    def monitor():
        while not stop.wait(.05):
            sample()
    thread=Thread(target=monitor,daemon=True)
    thread.start()
    try:
        with sdpa_kernel(SDPBackend.MATH):
            yield
    finally:
        torch.mps.synchronize()
        stop.set()
        thread.join()
        sample()
        stats["wall_seconds"]=time.monotonic()-start
