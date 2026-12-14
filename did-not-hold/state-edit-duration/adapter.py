"""Copied from question-swap/adapter.py at 8db307c8; regular now loads in FP32.

M1 no-cache loop exits. Schedules and offline loader adapted from M0 at 2d3af489."""
from contextlib import nullcontext
from dataclasses import dataclass
from unittest.mock import patch
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoModelForCausalLM
from transformers.masking_utils import create_causal_mask
from prepare import PINS, cachefile, vocab
from attention import fp32_attention
import json

@dataclass
class Context:
    ids: torch.Tensor
    emb: torch.Tensor
    pos: object
    values: dict

class Adapter:
    def __init__(self,name):
        self.name=name
        spec=PINS[name]
        self.depth=16 if name=="regular" else spec["native_depth"]
        self.dtype=torch.float32 if name in ("llama4","llama32","regular") else torch.float16
        self.tokenizer=vocab(name)
        if name=="parcae":
            from parcae_lm.models.config import RoPESettings
            from parcae_lm.models.parcae.config import ParcaeConfig
            config=json.loads(cachefile(spec,"config.json").read_text())
            assert config.pop("_class_name")=="ParcaeConfig"
            config["rope_settings"]=RoPESettings(**config["rope_settings"])
            config["skip_initialization"]=True
            m=ParcaeConfig(**config).construct_model()
            state=torch.load(cachefile(spec,"pytorch_model.bin"),weights_only=True,mmap=True,map_location="cpu")
            m.load_state_dict(state,strict=True)
            del state
            m.to(device="mps",dtype=self.dtype)
        else:
            kwargs={"attn_implementation":"eager"} if name=="ouro" else (
                {"attn_implementation":"sdpa"} if name=="regular" else {})
            m=AutoModelForCausalLM.from_pretrained(spec["repo"],revision=spec["revision"],
                code_revision=spec["revision"],trust_remote_code=name!="regular",local_files_only=True,
                use_safetensors=True,torch_dtype=self.dtype,device_map={"":"mps"},**kwargs)
            assert m.config._commit_hash==spec["revision"]
        self.m=m.eval().requires_grad_(False)
        self.raven=name in ("llama4","llama32","huginn")
        self.stack=m.transformer if self.raven or name=="parcae" else m.model
        if self.raven: assert m.config.test_time_noise==0

    def math(self):
        return sdpa_kernel(SDPBackend.MATH)

    def precision(self):
        return fp32_attention() if self.name=="parcae" else nullcontext()

    def ids(self,s):
        return self.tokenizer.encode(s,add_special_tokens=False).ids

    def context(self,seqs):
        ids=torch.tensor(seqs,device="mps",dtype=torch.long)
        st=self.stack
        values={}
        if self.raven or self.name=="parcae":
            emb=st.wte(ids)*self.m.emb_scale
            pos=(self.m.rotary_emb(emb,torch.arange(ids.shape[1],device="mps")[None])
                 if self.name.startswith("llama") else self.m.freqs_cis[:,:ids.shape[1]])
            if self.name=="parcae":
                values={k:layer(ids) for k,layer in self.m.value_embeds.items()}
                for i,layer in enumerate(st.prelude):
                    emb=layer(emb,pos,None,ve=values.get(str(i)))
                emb=st.ln_prelude(emb)
            else:
                for i,layer in enumerate(st.prelude):
                    emb=layer(emb,pos,torch.tensor(i),None,None)
        else:
            emb=st.embed_tokens(ids)
            idx=torch.arange(ids.shape[1],device=ids.device)
            mask=create_causal_mask(config=self.m.config,input_embeds=emb,attention_mask=None,
                        cache_position=idx,past_key_values=None,position_ids=idx[None])
            pos=dict(attention_mask=mask,cache_position=idx,use_cache=False,position_ids=idx[None],
                     position_embeddings=st.rotary_emb(emb,idx[None]))
        return Context(ids,emb,pos,values)

    def initial(self,c,seeds):
        if self.name in ("ouro","regular"): return c.emb
        template=c.emb.new_empty((1,512,c.emb.shape[-1]))
        draws={}
        for seed in dict.fromkeys(seeds):
            torch.mps.manual_seed(seed)
            draws[seed]=self.m.initialize_state(template)[:,:c.ids.shape[1]].clone()
        return torch.cat([draws[s] for s in seeds])

    def step(self,h,c,d):
        st=self.stack
        if self.raven:
            idx=len(st.prelude)-1+(d-1)*len(st.core_block)
            return self.m.core_block_forward(h,c.emb,c.pos,None,None,torch.tensor(idx),d-1)[0]
        if self.name=="parcae":
            h=st.adapter(h,c.emb)
            for i,layer in enumerate(st.core_block,len(st.prelude)):
                h=layer(h,c.pos,None,ve=c.values.get(str(i)))
            return h
        if self.name=="regular":
            return st.layers[d-1](h,**c.pos)
        for layer in st.layers:
            h=layer(h,current_ut=d-1,**c.pos)
        return st.norm(h)

    def read(self,h,c):
        st=self.stack
        if self.raven:
            if self.name=="huginn":h=st.ln_f(h)
            for i,layer in enumerate(st.coda,1):
                h=layer(h,c.pos,torch.tensor(-i),None,None)
            h=st.ln_f(h)
        elif self.name=="parcae":
            h=st.C(h)
            for i,layer in enumerate(st.coda,len(st.core_block)+len(st.prelude)):
                h=layer(h,c.pos,None,ve=c.values.get(str(i)))
            h=st.ln_f(h)
        elif self.name=="regular":
            h=st.norm(h)
        logits=self.m.lm_head(h[:,-1].contiguous()).float()
        if self.name=="parcae":
            logits=logits*self.m.config.init.logit_scale
            cap=self.m.config.logit_softcap
            if cap is not None:logits=cap*torch.tanh(logits/cap)
        return logits

    def native(self,c,initial):
        if self.raven:
            result=self.m(c.ids,input_states=initial,num_steps=self.depth,use_cache=False).logits
        elif self.name=="parcae":
            with patch.object(self.m,"initialize_state",return_value=initial.clone()):
                result=self.m(c.ids,num_steps_pair=(self.depth,0),return_logits=True)["logits"]
        else:
            kwargs={"exit_at_step":self.depth-1} if self.name=="ouro" else {}
            result=self.m(c.ids,logits_to_keep=1,use_cache=False,**kwargs).logits
        return result[:,-1].float()
