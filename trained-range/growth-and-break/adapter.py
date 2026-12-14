"""No-cache checkpoint paths adapted from M0 and M1 at 65ac0295."""
from dataclasses import dataclass
from unittest.mock import patch

import torch

from native import PINS, load


@dataclass
class Context:
    ids: torch.Tensor
    lengths: list
    emb: torch.Tensor
    pos: object
    values: dict
    initial: torch.Tensor


class Adapter:
    def __init__(self, name):
        self.name = name
        self.native_depth = PINS[name]["native_depth"]
        self.raven = name.startswith("llama") or name == "huginn"
        self.m, self.tok = load(name, torch.float32)
        if name == "parcae":
            # M0 loads tokenizer.json directly. Its native EOS is special token 1.
            assert self.tok.convert_tokens_to_ids("<|eos|>") == 1
            self.tok.eos_token = "<|eos|>"
        self.m.requires_grad_(False)
        self.st = self.m.transformer if self.raven or name == "parcae" else self.m.model
        self.random_state = None
        if self.raven:
            assert self.m.config.test_time_noise == 0

    def encode(self, text):
        if self.name == "nanbeige":
            text = self.tok.apply_chat_template([{"role":"user","content":text}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return self.tok.encode(text, add_special_tokens=False)

    def context(self, seqs):
        lengths = list(map(len, seqs))
        width = max(lengths)
        ids = torch.tensor([s + [0] * (width - len(s)) for s in seqs], device="mps")
        seqpos = torch.arange(width, device=ids.device)
        st, name = self.st, self.name
        values = {}
        if self.raven or name == "parcae":
            emb = st.wte(ids) * self.m.emb_scale
            pos = (self.m.rotary_emb(emb, seqpos[None]) if name.startswith("llama")
                   else self.m.freqs_cis[:, :width])
            if name == "parcae":
                values = {k: layer(ids) for k, layer in self.m.value_embeds.items()}
                for i, layer in enumerate(st.prelude):
                    emb = layer(emb, pos, None, ve=values.get(str(i)))
                emb = st.ln_prelude(emb)
            else:
                for i, layer in enumerate(st.prelude):
                    emb = layer(emb, pos, torch.tensor(i), None, None)
            if self.random_state is None:
                torch.mps.manual_seed(17)
                template = emb.new_empty(1, 512, emb.shape[-1])
                self.random_state = self.m.initialize_state(template)
            initial = self.random_state[:, :width].expand(len(seqs), -1, -1).contiguous()
        else:
            emb = st.embed_tokens(ids)
            if name == "nanbeige":
                assert st.ngram_embeddings is None and not st.ngram_layer_fusion
                assert st._get_layer_execution_order() == [(i,None) for i in range(22)]
                mask = st._update_causal_mask(None, emb, seqpos, None, False)
                pos = dict(attention_mask=mask, position_ids=seqpos[None], use_cache=False,
                           cache_position=seqpos)
            elif name == "dory":
                from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
                kw = dict(config=self.m.config, inputs_embeds=emb, attention_mask=None,
                          cache=None, position_ids=seqpos[None])
                masks = dict(full_attention=create_causal_mask(**kw),
                             sliding_attention=create_sliding_window_causal_mask(**kw))
                pos = {k:dict(attention_mask=masks[k], position_embeddings=st.rotary_emb(emb,seqpos[None],k),
                              cache=None) for k in {layer.attention_type for layer in st.layers}}
                for layer in st.layers[:self.m.config.n_input_layers]:
                    emb = layer(emb, **pos[layer.attention_type])
                values["input"] = st.norm(emb)
            else:
                from transformers.masking_utils import create_causal_mask
                mask = create_causal_mask(config=self.m.config, input_embeds=emb, attention_mask=None,
                    cache_position=seqpos, past_key_values=None, position_ids=seqpos[None])
                pos = dict(attention_mask=mask, cache_position=seqpos, use_cache=False,
                           position_ids=seqpos[None], position_embeddings=st.rotary_emb(emb,seqpos[None]))
                if name == "regular":
                    assert len(st.layers) == 16
                    for layer in st.layers[:6]:
                        emb = layer(emb, **pos)
            initial = emb
        return Context(ids, lengths, emb, pos, values, initial)

    def step(self, h, c, depth):
        st, name = self.st, self.name
        if self.raven:
            index = len(st.prelude) - 1 + (depth - 1) * len(st.core_block)
            return self.m.core_block_forward(h, c.emb, c.pos, None, None, torch.tensor(index), depth-1)[0]
        if name == "parcae":
            h = st.adapter(h, c.emb)
            for i, layer in enumerate(st.core_block, len(st.prelude)):
                h = layer(h, c.pos, None, ve=c.values.get(str(i)))
        elif name == "regular":
            for layer in st.layers[6:12]:
                h = layer(h, **c.pos)
        elif name == "dory":
            start = self.m.config.n_input_layers
            end = start + self.m.config.n_recurrent_layers
            h = st.norm(h) + c.values["input"]
            for layer in st.layers[start:end]:
                h = layer(h, **c.pos[layer.attention_type])
        else:
            for layer in st.layers:
                if name == "nanbeige":
                    h = layer(h, loop_idx=depth-1, **c.pos)[0]
                else:
                    h = layer(h, current_ut=depth-1, **c.pos)
            h = st.norm(h)
        return h

    def logits(self, h, c, positions):
        st, name = self.st, self.name
        if self.raven:
            if name == "huginn":
                h = st.ln_f(h)
            for i, layer in enumerate(st.coda, 1):
                h = layer(h, c.pos, torch.tensor(-i), None, None)
            h = st.ln_f(h)
        elif name == "parcae":
            h = st.C(h)
            for i, layer in enumerate(st.coda, len(st.prelude)+len(st.core_block)):
                h = layer(h, c.pos, None, ve=c.values.get(str(i)))
            h = st.ln_f(h)
        elif name == "regular":
            for layer in st.layers[12:]:
                h = layer(h, **c.pos)
            h = st.norm(h)
        elif name == "dory":
            for layer in st.layers[-self.m.config.n_output_layers:]:
                h = layer(h, **c.pos[layer.attention_type])
            h = st.norm(h)
        logits = self.m.lm_head(h[positions].contiguous()).float()
        if name == "parcae":
            logits = logits * self.m.config.init.logit_scale
            cap = self.m.config.logit_softcap
            if cap is not None:
                logits = cap * torch.tanh(logits/cap)
        return logits

    def native(self, c):
        if self.raven:
            return self.m(c.ids, input_states=c.initial, num_steps=self.native_depth,
                          use_cache=False).logits[:, -1]
        if self.name == "parcae":
            with patch.object(self.m, "initialize_state", return_value=c.initial.clone()):
                return self.m(c.ids, num_steps_pair=(self.native_depth,0), return_logits=True)["logits"][:, -1]
        kw = {"exit_at_step":self.native_depth-1} if self.name == "ouro" else {}
        return self.m(c.ids, use_cache=False, **kw).logits[:, -1]
