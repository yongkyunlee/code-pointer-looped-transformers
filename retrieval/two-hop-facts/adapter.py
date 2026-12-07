"""Read logits after any loop count. Ported from question-swap/adapter.py (MPS) to one CUDA device.

step()/read() follow the archived schedules for Huginn and the recurrent Llamas (prelude, core
calls that re-read the prelude output, coda) and for Ouro (24 or 48 shared layers, normalized state
carried between loops). Regular Llama and Qwen run their native forward only.
"""
from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.masking_utils import create_causal_mask

MODELS = {
    "ouro14": dict(repo="ByteDance/Ouro-1.4B", revision="574fa66cb8bf5abdc979642d01cf2b79b16bfab1",
                   kind="ouro", native=4, depths=(1, 2, 3, 4, 6, 8)),
    "ouro26": dict(repo="ByteDance/Ouro-2.6B", revision="1ed04250da1a9936042725d302e81c8fa2ab5abd",
                   kind="ouro", native=4, depths=(1, 2, 3, 4, 6, 8)),
    "huginn": dict(repo="tomg-group-umd/huginn-0125", revision="bb6621b65e90b6a4b9b29ef88dc83866d450470c",
                   kind="raven", native=32, depths=(4, 8, 16, 32)),
    "llama4": dict(repo="smcleish/Recurrent-Llama-3.2-train-recurrence-4",
                   revision="c466903f9ab35d827438d6a3fffcca95c47a5c1e", kind="raven", native=4,
                   depths=(1, 2, 4, 8, 16, 32)),
    "llama32": dict(repo="smcleish/Recurrent-Llama-3.2-train-recurrence-32",
                    revision="a5f6f126e9d9302445346844f1d7d29d111a06eb", kind="raven", native=32,
                    depths=(1, 2, 4, 8, 16, 32)),
    "regular": dict(repo="smcleish/Llama-3.2-non-recurrent-posttrained",
                    revision="004e96ace360c1a37c08f4555227136e845087b3", kind="dense", native=1, depths=(1,)),
    "qwen": dict(repo="Qwen/Qwen2.5-1.5B", revision="8faed761d45a263340a0528343f099c05c9a4323",
                 kind="dense", native=1, depths=(1,)),
}
STATE_SEED = 1729


@dataclass
class Context:
    ids: torch.Tensor
    emb: torch.Tensor
    pos: object


class Adapter:
    def __init__(self, name, device, dtype=torch.float16):
        self.name, self.spec, self.device, self.dtype = name, MODELS[name], device, dtype
        self.kind = self.spec["kind"]
        kwargs = {"attn_implementation": "eager"} if self.kind == "ouro" else (
            {"attn_implementation": "sdpa"} if self.kind == "dense" else {})
        remote = self.kind != "dense"
        self.tokenizer = AutoTokenizer.from_pretrained(self.spec["repo"], revision=self.spec["revision"],
                                                       trust_remote_code=remote)
        m = AutoModelForCausalLM.from_pretrained(self.spec["repo"], revision=self.spec["revision"],
                                                 code_revision=self.spec["revision"], trust_remote_code=remote,
                                                 use_safetensors=True, torch_dtype=dtype,
                                                 device_map={"": device}, **kwargs)
        self.m = m.eval().requires_grad_(False)
        if self.kind == "raven":
            self.stack = m.transformer
            assert m.config.test_time_noise == 0
        else:
            self.stack = m.model

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    # -------------------------------------------------------------- loop schedule
    def context(self, ids):
        st = self.stack
        if self.kind == "raven":
            emb = st.wte(ids) * self.m.emb_scale
            pos = (self.m.rotary_emb(emb, torch.arange(ids.shape[1], device=ids.device)[None])
                   if self.name.startswith("llama") else self.m.freqs_cis[:, :ids.shape[1]])
            for i, layer in enumerate(st.prelude):
                emb = layer(emb, pos, torch.tensor(i), None, None)
            return Context(ids, emb, pos)
        emb = st.embed_tokens(ids)
        idx = torch.arange(ids.shape[1], device=ids.device)
        mask = create_causal_mask(config=self.m.config, input_embeds=emb, attention_mask=None,
                                  cache_position=idx, past_key_values=None, position_ids=idx[None])
        pos = dict(attention_mask=mask, cache_position=idx, use_cache=False, position_ids=idx[None],
                   position_embeddings=st.rotary_emb(emb, idx[None]))
        return Context(ids, emb, pos)

    def initial(self, c):
        if self.kind == "ouro":
            return c.emb
        template = c.emb.new_empty((1, 512, c.emb.shape[-1]))
        torch.manual_seed(STATE_SEED)
        torch.cuda.manual_seed(STATE_SEED)
        state = self.m.initialize_state(template)[:, :c.ids.shape[1]]
        return state.expand(c.ids.shape[0], -1, -1).contiguous()

    def step(self, h, c, d):
        st = self.stack
        if self.kind == "raven":
            idx = len(st.prelude) - 1 + (d - 1) * len(st.core_block)
            return self.m.core_block_forward(h, c.emb, c.pos, None, None, torch.tensor(idx), d - 1)[0]
        for layer in st.layers:
            h = layer(h, current_ut=d - 1, **c.pos)
        return st.norm(h)

    def read(self, h, c, positions):
        st = self.stack
        if self.kind == "raven":
            if self.name == "huginn":
                h = st.ln_f(h)
            for i, layer in enumerate(st.coda, 1):
                h = layer(h, c.pos, torch.tensor(-i), None, None)
            h = st.ln_f(h)
        return self.m.lm_head(h[:, positions].contiguous()).float()

    @torch.no_grad()
    def sweep(self, ids, positions):
        """Yield (depth, logits[B, P, V]) at every depth listed for this model."""
        if self.kind == "dense":
            yield 1, self.m(ids, use_cache=False).logits[:, positions].float()
            return
        depths = self.spec["depths"]
        c = self.context(ids)
        h = self.initial(c)
        for d in range(1, max(depths) + 1):
            h = self.step(h, c, d)
            if d in depths:
                yield d, self.read(h, c, positions)

    @torch.no_grad()
    def native(self, ids):
        """Logits at the last position from the model's own forward at its native depth."""
        if self.kind == "dense":
            return self.m(ids, use_cache=False).logits[:, -1].float()
        if self.kind == "raven":
            c = self.context(ids)
            return self.m(ids, input_states=self.initial(c), num_steps=self.spec["native"],
                          use_cache=False).logits[:, -1].float()
        return self.m(ids, logits_to_keep=1, use_cache=False,
                      exit_at_step=self.spec["native"] - 1).logits[:, -1].float()
