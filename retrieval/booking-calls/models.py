"""Pinned, fixed-depth greedy decoders. Run checkpoint code only inside the Kaggle worker."""
import gc
import re
from collections import OrderedDict, defaultdict
from pathlib import Path

import numpy as np
import torch
import transformers
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoModelForCausalLM, AutoTokenizer


def _spec(repo, revision, trained_depth, base, per):
    return dict(repo=repo, revision=revision, trained_depth=trained_depth, base=base, per=per)


SPECS = {
    "ouro14": _spec("ByteDance/Ouro-1.4B", "574fa66cb8bf5abdc979642d01cf2b79b16bfab1", 4, 0, 24),
    "ouro26": _spec("ByteDance/Ouro-2.6B", "1ed04250da1a9936042725d302e81c8fa2ab5abd", 4, 0, 48),
    "regular": _spec("smcleish/Llama-3.2-non-recurrent-posttrained", "004e96ace360c1a37c08f4555227136e845087b3", 1, 16, 0),
}
for _d, _sha in [
    (4, "c466903f9ab35d827438d6a3fffcca95c47a5c1e"),
    (8, "45f95e3b88202225e9f948db4441a188b38e7d15"),
    (16, "157b949fdb897c0476551b8d27978310cd991268"),
    (32, "a5f6f126e9d9302445346844f1d7d29d111a06eb"),
]:
    SPECS[f"r{_d}"] = _spec(f"smcleish/Recurrent-Llama-3.2-train-recurrence-{_d}", _sha, _d, 8, 6)


class BlockCache:
    """Full KV per logical block. Raven uses negative indices for its coda."""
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
        entry = self.entries.get(layer_idx)
        return entry[0].shape[2] if entry is not None else 0

    def reorder_cache(self, indices):
        self.entries = {i: (k.index_select(0, indices), v.index_select(0, indices))
                        for i, (k, v) in self.entries.items()}


def _line(raw):
    """Line protocol tolerates a blank prefix. A merged newline token can contain the next text."""
    match = re.search(r"[^\r\n]*\S[^\r\n]*?(?:\r\n|\n|\r)", raw, flags=re.ASCII)
    if match:
        return raw[:match.end()].rstrip("\r\n")
    return None


def _distances(actual, reference):
    actual = torch.from_numpy(actual).double()
    reference = torch.from_numpy(reference).double()
    a = actual - actual.mean()
    b = reference - reference.mean()
    log_ref = reference.log_softmax(-1)
    return dict(relative_rms=float((a-b).norm() / b.norm()),
                kl=float((log_ref.exp() * (log_ref - actual.log_softmax(-1))).sum()),
                max_abs=float((actual-reference).abs().max()), reference_top1=int(reference.argmax()),
                actual_top1=int(actual.argmax()))


class Engine:
    def __init__(self, name):
        assert Path("/kaggle/working").is_dir() and torch.cuda.device_count() == 1
        assert "T4" in torch.cuda.get_device_name(0)
        self.name = name
        self.spec = SPECS[name]
        self.raven = bool(re.fullmatch(r"r\d+", name))
        self.ouro = name.startswith("ouro")
        torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(False)
        self.tokenizer = AutoTokenizer.from_pretrained(self.spec["repo"], revision=self.spec["revision"],
                                                      use_fast=True)
        self.model = self._load(torch.float16)
        self.eos = {self.tokenizer.eos_token_id} - {None}
        assert self.eos and self.tokenizer.is_fast
        self.validated = False
        self.noise = OrderedDict()
        self.measured_blocks = {}

    def _load(self, dtype):
        args = {} if self.raven else dict(attn_implementation="eager" if self.ouro else "sdpa")
        spec = self.spec
        m = AutoModelForCausalLM.from_pretrained(
            spec["repo"], revision=spec["revision"], code_revision=spec["revision"],
            trust_remote_code=self.raven or self.ouro, use_safetensors=True, torch_dtype=dtype,
            device_map={"": "cuda:0"}, **args,
        ).eval().requires_grad_(False)
        assert m.config._commit_hash == spec["revision"] and m.get_input_embeddings().weight.dtype == dtype
        if self.raven:
            assert m.config.test_time_noise == 0 and m.config.mean_recurrence == spec["trained_depth"]
            assert [len(m.transformer[k]) for k in ("prelude", "core_block", "coda")] == [4, 6, 4]
        elif self.ouro:
            assert m.model.total_ut_steps == 4 and len(m.model.layers) == spec["per"]
            assert not m.model.has_sliding_layers
        else:
            assert len(m.model.layers) == 16
        return m

    def _blocks(self):
        if self.raven:
            m = self.model.transformer
            return [*m.prelude, *m.core_block, *m.coda]
        return self.model.model.layers

    def _states(self, seed):
        # Same position always gets the same latent, including after cache compaction
        # and across precision checks. Use the released initializer on a fixed CPU template.
        if seed in self.noise:
            self.noise.move_to_end(seed)
            return self.noise[seed]
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            template = torch.empty(1, 1024, self.model.config.n_embd, dtype=torch.float32)
            self.noise[seed] = self.model.initialize_state(template)[0].half()
        if len(self.noise) > 16:
            self.noise.popitem(last=False)
        return self.noise[seed]

    def _forward(self, ids, seeds, depth, mask, positions, cache, *, cached=True, native=False):
        m = self.model
        dtype = m.get_input_embeddings().weight.dtype
        if self.raven:
            assert positions.max() < 1024 and bool(mask.all())
            latent = torch.stack([self._states(seed)[pos.cpu()] for seed, pos in zip(seeds, positions)])
            r = m(ids, input_states=latent.to(device=ids.device, dtype=dtype), position_ids=positions,
                  num_steps=depth, past_key_values=cache if cache is not None else (BlockCache() if cached else None),
                  use_cache=cached)
            return r.logits[:, -1].float(), r.past_key_values, None
        if self.ouro:
            # Set both limits; one controls the loop and the other sizes the KV cache.
            m.model.total_ut_steps = m.config.total_ut_steps = depth
            if native:
                r = m(ids, position_ids=positions, attention_mask=mask, use_cache=False,
                      exit_at_step=depth - 1, logits_to_keep=1)
                return r.logits[:, -1].float(), None, None
            # The release's eager attention consumes a 4-D additive mask. Build it
            # explicitly because its custom cache doesn't implement HF get_mask_sizes.
            width = mask.shape[1]
            qi = torch.arange(width - ids.shape[1], width, device=ids.device)
            allow = mask[:, None, None, :] & (torch.arange(width, device=ids.device) <= qi[:, None])
            bias = torch.zeros_like(allow, dtype=dtype).masked_fill_(~allow, torch.finfo(dtype).min)
            # The released cache assigns to HF 4.55's read-only key_cache property.
            # Ouro's needs_universal_cache explicitly accepts a non-HF cache. Its
            # attention addresses each pass using (pass * num_layers + layer).
            kv = BlockCache() if cached and cache is None else cache
            out, states, hazards = m.model(input_ids=ids, position_ids=positions,
                                           attention_mask={"full_attention": bias}, use_cache=cached,
                                           past_key_values=kv)
            if cached:
                assert out.past_key_values is kv
                assert len(kv.entries) == depth*self.spec["per"]
                assert kv.get_seq_length() == width and kv.get_seq_length(depth*self.spec["per"] - 1) == width
            logits = m.lm_head(states[-1][:, -1]).float()
            cdf = None
            if depth == self.spec["trained_depth"] and cache is None:
                hazards = torch.cat([h[:, -1] for h in hazards], dim=-1).float().sigmoid()
                cdf = 1 - (1 - hazards).cumprod(-1)
                cdf[:, -1] = 1
            return logits, out.past_key_values, cdf
        assert depth == 1
        r = m(ids, attention_mask=mask, position_ids=positions, past_key_values=cache,
              use_cache=cached, logits_to_keep=1)
        return r.logits[:, -1].float(), r.past_key_values, None

    def _prepare(self, tokens):
        width = max(map(len, tokens))
        assert all(tokens)
        padded = [[0] * (width-len(t)) + t for t in tokens]
        ids = torch.tensor(padded, device="cuda")
        lengths = torch.tensor(list(map(len, tokens)), device="cuda")
        mask = torch.arange(width, device="cuda") >= (width-lengths[:, None])
        positions = (mask.long().cumsum(-1) - 1).clamp_min(0)
        return ids, mask, positions

    @torch.inference_mode()
    def validate(self, out_dir):
        """Compare a cached prefill and a forced next token with independent full-prefix forwards."""
        import json
        out_dir = Path(out_dir)
        out_dir.mkdir(exist_ok=True, parents=True)
        native_depth = self.spec["trained_depth"]
        probes = ["The capital of France is Paris", 'Return one JSON call. Call: {"name"']
        arrays, report = {}, {}
        counts = {}
        seed = 23051
        with sdpa_kernel(SDPBackend.MATH):
            for i, prompt in enumerate(probes):
                tokens = self.tokenizer.encode(prompt, add_special_tokens=False)
                ids, mask, pos = self._prepare([tokens])
                depth_list = [native_depth] if i or self.name == "regular" else [1, native_depth, native_depth + 1]
                for d in depth_list:
                    calls = []
                    handles = [b.register_forward_hook(lambda *_: calls.append(1)) for b in self._blocks()]
                    try:
                        a, cache, _ = self._forward(ids[:, :-1], [seed], d, mask[:, :-1], pos[:, :-1], None)
                        calls_prefill = len(calls)
                        b, _, _ = self._forward(ids[:, -1:], [seed], d, mask, pos[:, -1:], cache)
                    finally:
                        for h in handles:
                            h.remove()
                    del cache
                    key = f"p{i}_d{d}"
                    counts[key] = [calls_prefill, len(calls)-calls_prefill]
                    assert counts[key] == [self.spec["base"] + d*self.spec["per"]] * 2
                    for phase, end, v in [("prefill", -1, a), ("decode", len(tokens), b)]:
                        head = f"{key}_{phase}"
                        ref, _, _ = self._forward(ids[:, :end], [seed], d, mask[:, :end], pos[:, :end],
                                                  None, cached=False, native=True)
                        arrays[f"{head}_actual"] = v[0].cpu().numpy()
                        arrays[f"{head}_native16"] = ref[0].cpu().numpy()
            # A separate load reads original checkpoint tensors in fp32. Only one
            # copy resides on the T4 at any point, including the 2.6B checkpoint.
            self.model = None
            gc.collect()
            torch.cuda.empty_cache()
            self.model = self._load(torch.float32)
            for i, prompt in enumerate(probes):
                tokens = self.tokenizer.encode(prompt, add_special_tokens=False)
                ids, mask, pos = self._prepare([tokens])
                for phase, end in [("prefill", -1), ("decode", len(tokens))]:
                    ref, _, _ = self._forward(ids[:, :end], [seed], native_depth, mask[:, :end], pos[:, :end],
                                              None, cached=False, native=True)
                    arrays[f"p{i}_d{native_depth}_{phase}_native32"] = ref[0].cpu().numpy()
        self.model = None
        gc.collect()
        torch.cuda.empty_cache()
        # Native outputs and measured outputs are retained in their original float32 logit units.
        np.savez_compressed(out_dir / f"{self.name}-logits.npz", **arrays)
        for key, arr in arrays.items():
            if key.endswith("_actual"):
                continue
            base, mode = key.rsplit("_", 1)
            report[key] = _distances(arrays[base+"_actual"], arr)
            rms_limit, kl_limit = (.08, .03) if mode == "native32" else (.025, .005)
            r = report[key]
            r["passed"] = (r["relative_rms"] <= rms_limit and r["kl"] <= kl_limit
                           and np.isfinite(arrays[base+"_actual"]).all().item() and np.isfinite(arr).all().item())
        result = dict(name=self.name, **self.spec, gpu=torch.cuda.get_device_name(0),
                      torch=str(torch.__version__), transformers=transformers.__version__,
                      executed_blocks=counts, checks=report, passed=all(r["passed"] for r in report.values()))
        (out_dir / f"{self.name}-reference.json").write_text(json.dumps(result, indent=2) + "\n")
        if not result["passed"]:
            raise RuntimeError(f"{self.name}: reference mismatch; inspect reference.json and logits.npz")
        self.model = self._load(torch.float16)
        self.validated = True
        return result

    @torch.inference_mode()
    def generate(self, prompts, seeds, depth, max_new_tokens):
        assert self.validated and len(prompts) == len(seeds) and prompts and depth >= 1 and max_new_tokens >= 1
        tokens = [self.tokenizer.encode(p, add_special_tokens=False) for p in prompts]
        if self.raven and max(map(len, tokens)) + max_new_tokens > 1024:
            raise ValueError("Prompt plus decoding budget exceeds 1024 positions")
        groups = defaultdict(list)
        for i, ids in enumerate(tokens):
            groups[len(ids) if self.raven else 0].append(i)
        results = [None] * len(prompts)

        def run(indices):
            try:
                batch = self._generate([tokens[i] for i in indices], [seeds[i] for i in indices],
                                       depth, max_new_tokens)
            except torch.cuda.OutOfMemoryError:
                if len(indices) == 1:
                    raise
            else:
                for idx, row in zip(indices, batch, strict=True):
                    results[idx] = row
                return
            # Catch outside the traceback's lifetime so failed CUDA buffers can be freed.
            gc.collect()
            torch.cuda.empty_cache()
            mid = len(indices) // 2
            run(indices[:mid])
            run(indices[mid:])

        with sdpa_kernel(SDPBackend.MATH):
            for indices in groups.values():
                run(indices)
        return results

    def _generate(self, tokens, seeds, depth, max_new):
        ids, mask, positions = self._prepare(tokens)
        width = ids.shape[1]
        cache = None
        active = list(range(len(tokens)))
        emitted = [[] for _ in tokens]
        rows = [None] * len(tokens)
        gate = [None] * len(tokens)
        confidence = [None] * len(tokens)
        for step in range(max_new):
            # Count actual decoder invocations once at every measured depth,
            # including sweeps beyond the validation probes.
            handles = []
            if depth not in self.measured_blocks:
                calls = []
                handles = [b.register_forward_hook(lambda *_: calls.append(1)) for b in self._blocks()]
            try:
                logits, cache, cdf = self._forward(ids, [seeds[i] for i in active], depth, mask, positions, cache)
            finally:
                for h in handles:
                    h.remove()
            if handles:
                assert len(calls) == self.spec["base"] + depth*self.spec["per"]
                self.measured_blocks[depth] = len(calls)
            if not torch.isfinite(logits).all():
                raise FloatingPointError(f"Non-finite logits for {self.name} depth {depth} step {step}")
            next_ids = logits.argmax(-1)
            if step == 0:
                confidence = logits.softmax(-1).amax(-1).tolist()
                if cdf is not None:
                    gate = cdf.tolist()
            keep = []
            for j, (i, token) in enumerate(zip(active, next_ids.tolist(), strict=True)):
                emitted[i].append(token)
                eos = token in self.eos
                raw = self.tokenizer.decode(emitted[i], skip_special_tokens=False,
                                            clean_up_tokenization_spaces=False)
                response = self.tokenizer.decode(emitted[i][:-1], skip_special_tokens=False,
                                                 clean_up_tokenization_spaces=False) if eos else raw
                line = _line(response)
                if line is not None:
                    stop = "newline"
                    response = line
                elif eos:
                    stop = "eos"
                elif step == max_new - 1:
                    stop = "limit"
                else:
                    keep.append(j)
                    continue
                bpt = self.measured_blocks[depth]
                logical = len(tokens[i]) + step
                gd = next((k for k, p in enumerate(gate[i] or [], 1) if p >= .5), None)
                rows[i] = dict(text=response, raw_decoded=raw, token_ids=emitted[i], stop=stop,
                               prompt_tokens=len(tokens[i]), prefill_width=width, processed_tokens=logical,
                               blocks_per_token=bpt, block_tokens=bpt*logical, padded_block_tokens=bpt*(width+step),
                               first_confidence=confidence[i], gate_depth=gd, gate_cdf=gate[i])
            if not keep:
                break
            indices = torch.tensor(keep, dtype=torch.long, device="cuda")
            if len(keep) != len(active):
                cache.reorder_cache(indices)
                mask = mask.index_select(0, indices)
                active = [active[j] for j in keep]
            ids = next_ids[indices, None]
            positions = mask.long().sum(-1, keepdim=True)
            mask = torch.cat((mask, torch.ones_like(mask[:, :1])), dim=1)
        return rows
