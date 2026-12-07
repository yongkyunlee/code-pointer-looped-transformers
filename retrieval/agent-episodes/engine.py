"""Fixed-depth cached sessions and grammar-constrained call decoding for looped and regular checkpoints.

Session.feed(tokens, depth) appends tokens to one KV-cached transcript at a loop count. For Ouro, one forward at
depth D also returns the readout after every loop 1..D, which is exact for a depth-k session on the same
transcript, because loop k never reads loops above k. choose() decodes one call by greedy search restricted to a
token trie of the legal calls.
"""
import copy
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SPECS = {
    "ouro14": dict(repo="ByteDance/Ouro-1.4B", revision="574fa66cb8bf5abdc979642d01cf2b79b16bfab1", kind="ouro",
                   native=4),
    "ouro26": dict(repo="ByteDance/Ouro-2.6B", revision="1ed04250da1a9936042725d302e81c8fa2ab5abd", kind="ouro",
                   native=4),
    "r4": dict(repo="smcleish/Recurrent-Llama-3.2-train-recurrence-4",
               revision="c466903f9ab35d827438d6a3fffcca95c47a5c1e", kind="raven", native=4),
    "huginn": dict(repo="tomg-group-umd/huginn-0125", revision="bb6621b65e90b6a4b9b29ef88dc83866d450470c",
                   kind="raven", native=32),
    "regular": dict(repo="smcleish/Llama-3.2-non-recurrent-posttrained",
                    revision="004e96ace360c1a37c08f4555227136e845087b3", kind="dense", native=1),
    "qwen": dict(repo="Qwen/Qwen2.5-1.5B", revision="8faed761d45a263340a0528343f099c05c9a4323", kind="dense",
                 native=1),
}
STATE_SEED = 1729
MAX_POS = 4096


class BlockCache:
    """Full KV per logical block index (Ouro: pass*layers+layer; raven: block index, negative for coda)."""
    def __init__(self):
        self.entries = {}

    def update(self, key, value, index, cache_kwargs=None):
        index = int(index)
        if index in self.entries:
            k, v = self.entries[index]
            key = torch.cat((k, key), dim=2)
            value = torch.cat((v, value), dim=2)
        self.entries[index] = (key, value)
        return key, value

    def get_seq_length(self, layer_idx=0):
        e = self.entries.get(layer_idx)
        return e[0].shape[2] if e is not None else 0


class Trie:
    def __init__(self, seqs):
        self.root = {}
        self.collisions = 0
        for i, s in enumerate(seqs):
            node = self.root
            for t in s:
                node = node.setdefault(t, {})
            if None in node:
                self.collisions += 1
            node[None] = i


class Model:
    def __init__(self, name, device, dtype=torch.float16):
        self.name, self.spec, self.device, self.dtype = name, SPECS[name], device, dtype
        self.kind = self.spec["kind"]
        remote = self.kind != "dense"
        self.tok = AutoTokenizer.from_pretrained(self.spec["repo"], revision=self.spec["revision"],
                                                 trust_remote_code=remote)
        kwargs = {"attn_implementation": "eager"} if self.kind == "ouro" else (
            {"attn_implementation": "sdpa"} if self.kind == "dense" else {})
        m = AutoModelForCausalLM.from_pretrained(self.spec["repo"], revision=self.spec["revision"],
                                                 code_revision=self.spec["revision"], trust_remote_code=remote,
                                                 use_safetensors=True, torch_dtype=dtype, device_map={"": device},
                                                 **kwargs)
        self.m = m.eval().requires_grad_(False)
        if device.type == "cuda" and self.kind == "raven":
            # Same attention kernel as W6's validated FP16 runs of recurrent Llama.
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(False)
        if self.kind == "ouro":
            self.per, self.base = len(m.model.layers), 0
        elif self.kind == "raven":
            assert m.config.test_time_noise == 0
            t = m.transformer
            self.per, self.base = len(t.core_block), len(t.prelude) + len(t.coda)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(STATE_SEED)
                template = torch.empty(1, MAX_POS, m.config.n_embd, dtype=torch.float32)
                self.noise = m.initialize_state(template)[0].to(device=device, dtype=dtype)
        else:
            self.per, self.base = m.config.num_hidden_layers, 0
        self.enc_cache = {}

    def blocks(self, depth):
        return self.base + depth * self.per

    def encode(self, text):
        hit = self.enc_cache.get(text)
        if hit is None:
            hit = self.tok.encode(text, add_special_tokens=False)
            if len(self.enc_cache) < 200000:
                self.enc_cache[text] = hit
        return hit

    def session(self, depth):
        return Session(self, depth)


class Session:
    def __init__(self, model, depth):
        self.M, self.depth = model, depth
        self.cache = BlockCache() if model.kind != "dense" else None
        self.len = 0
        self.pending = []
        self.logits = self.loops = self.gate = None
        self.block_tokens = 0          # sum over fed tokens of blocks executed
        self.fill_tokens = 0           # Ouro tokens fed below session depth (KV copied upward)

    def fork(self):
        """Copy of this session sharing the cached prefix. BlockCache.update never writes in place, so the
        tensors can be shared; HF DynamicCache does, so dense caches are copied."""
        s = Session.__new__(Session)
        s.__dict__.update(self.__dict__)
        s.pending = list(self.pending)
        if self.M.kind == "dense":
            s.cache = copy.deepcopy(self.cache)
        else:
            s.cache = BlockCache()
            s.cache.entries = dict(self.cache.entries)
        return s

    @torch.inference_mode()
    def feed(self, toks, depth=None, want_loops=False):
        toks = self.pending + list(toks)
        self.pending = []
        if not toks:
            return
        M, m = self.M, self.M.m
        d = depth or self.depth
        n = len(toks)
        if self.len + n > MAX_POS:
            raise OverflowError(f"{M.name}: transcript exceeds {MAX_POS} positions")
        ids = torch.tensor([toks], device=M.device)
        pos = torch.arange(self.len, self.len + n, device=M.device)
        self.loops = self.gate = None
        if M.kind == "ouro":
            m.model.total_ut_steps = m.config.total_ut_steps = d
            width = self.len + n
            allow = torch.arange(width, device=M.device)[None, :] <= pos[:, None]
            bias = torch.zeros((1, 1, n, width), dtype=M.dtype, device=M.device)
            bias.masked_fill_(~allow[None, None], torch.finfo(M.dtype).min)
            out, states, gates = m.model(input_ids=ids, position_ids=pos[None], attention_mask={"full_attention": bias},
                                         use_cache=True, past_key_values=self.cache)
            if d < self.depth:                # copy the last computed pass upward for the skipped passes
                L = M.per
                for p in range(d, self.depth):
                    for layer in range(L):
                        src_k, src_v = self.cache.entries[(d - 1) * L + layer]
                        self.cache.update(src_k[:, :, -n:], src_v[:, :, -n:], p * L + layer)
                self.fill_tokens += n
            self.logits = m.lm_head(states[-1][:, -1]).float()[0]
            if want_loops:
                self.loops = torch.stack([m.lm_head(s[:, -1]).float()[0] for s in states])
                self.gate = [float(torch.sigmoid(g[0, -1, 0])) for g in gates]
        elif M.kind == "raven":
            r = m(ids, input_states=M.noise[pos][None], cache_position=pos, num_steps=d,
                  past_key_values=self.cache, use_cache=True)
            self.logits = r.logits[0, -1].float()
        else:
            r = m(ids, position_ids=pos[None], past_key_values=self.cache, use_cache=True, logits_to_keep=1)
            self.cache = r.past_key_values
            self.logits = r.logits[0, -1].float()
        if not torch.isfinite(self.logits).all():
            raise FloatingPointError(f"{M.name}: non-finite logits at depth {d}")
        self.len += n
        self.block_tokens += n * M.blocks(d)

    def generate_line(self, max_new=48, depth=None):
        """Free greedy text until a token containing a newline (thinking arm)."""
        out = []
        for _ in range(max_new):
            t = int(self.logits.argmax())
            out.append(t)
            self.feed([t], depth=depth)
            if "\n" in self.M.tok.decode([t]):
                break
        else:
            nl = self.M.encode("\n")
            self.feed(nl, depth=depth)
            out += nl
        return out

    def choose(self, seqs, record_loops=False, decision_depth=None):
        """Greedy decoding restricted to the trie of candidate token sequences. Returns (index, info).

        Forced single-child tokens are fed in one chunk. The final chunk stays pending so it is fed with the
        next segment. Each branching node records the restricted argmax after every loop when available.
        """
        trie = Trie(seqs)
        node, prefix, branches = trie.root, [], []
        assert self.logits is not None
        while True:
            kids = [k for k in node if k is not None]
            if not kids:
                return node[None], dict(branches=branches, collisions=trie.collisions, tokens=len(prefix))
            if len(kids) == 1:
                t = kids[0]
            else:
                kid_t = torch.tensor(kids, device=self.logits.device)
                t = kids[int(self.logits[kid_t].argmax())]
                br = dict(pos=len(prefix), n=len(kids))
                if self.loops is not None:
                    per = self.loops[:, kid_t].argmax(-1).tolist()
                    br["loop_pick"] = [kids[i] == t for i in per]
                    br["gate"] = self.gate
                    lp = torch.log_softmax(self.loops[:, kid_t], -1)
                    br["loop_margin"] = [float(x) for x in (lp.max(-1).values - lp.topk(2, -1).values[:, 1])]
                branches.append(br)
            prefix.append(t)
            node = node[t]
            self.pending.append(t)
            if None in node and not [k for k in node if k is not None]:
                return node[None], dict(branches=branches, collisions=trie.collisions, tokens=len(prefix))
            if None in node:                   # a candidate ends here but a longer one continues; take the shorter
                return node[None], dict(branches=branches, collisions=trie.collisions, tokens=len(prefix))
            kids = [k for k in node if k is not None]
            if len(kids) > 1:                  # need logits for the next branching decision
                self.feed([], depth=decision_depth, want_loops=record_loops)
