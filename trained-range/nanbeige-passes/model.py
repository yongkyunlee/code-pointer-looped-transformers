"""Nanbeige on one Kaggle T4 per worker. Run validate() before generate()."""
import fcntl
import gc
import hashlib
import inspect
import json
import os
import platform
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from reference_audit import PROBES, summary

REPO = "Nanbeige/Nanbeige4.2-3B"
REVISION = "b82e54bd609793562a75cbf9337970a93369eab5"
MODEL_CODE_SHA256 = "e4f2ef33b3fc5f0f1cb8cb0dfcf9ae1e1c8bdbc52d590f0a3849283d3109ff45"
CONFIG_CODE_SHA256 = "b9a68ef0f8e477638c3eac979904ac2ab5d210f654bafd52e12f7cbbd030a743"
# W6, agent-tool-depth/models.py::_line. Preserve leading blanks in the scored text.
NONBLANK_LINE = re.compile(r"[^\r\n]*\S[^\r\n]*?(?:\r\n|\n|\r)", flags=re.ASCII)


class Engine:
    def __init__(self, device_index=0):
        if not Path("/kaggle/working").is_dir() or "T4" not in torch.cuda.get_device_name(device_index):
            raise RuntimeError("Nanbeige model work requires a Kaggle T4")
        if transformers.__version__ != "4.45.1":
            raise RuntimeError("Install the model card's transformers==4.45.1")
        self.device = torch.device("cuda", device_index)
        self.validated = False
        self.tokenizer = AutoTokenizer.from_pretrained(REPO, revision=REVISION,
                                                      code_revision=REVISION, use_fast=False,
                                                      trust_remote_code=True)
        # Two concurrent HF dynamic imports can race on their shared module cache.
        with open("/tmp/nanbeige-model-load.lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.model = self._load(torch.float16, str(self.device))
        if self.tokenizer.eos_token_id != 166101 or self.tokenizer.pad_token_id != 0:
            raise ValueError("Unexpected tokenizer")

    def _load(self, dtype, device):
        model = AutoModelForCausalLM.from_pretrained(
            REPO, revision=REVISION, code_revision=REVISION, torch_dtype=dtype,
            trust_remote_code=True, use_safetensors=True, device_map={"": device},
            attn_implementation="eager" if dtype == torch.float32 else "sdpa",
        ).eval().requires_grad_(False)
        assert model.config._commit_hash == REVISION and model.get_input_embeddings().weight.dtype == dtype
        for cls, digest in ((type(model), MODEL_CODE_SHA256), (type(model.config), CONFIG_CODE_SHA256)):
            assert hashlib.sha256(Path(inspect.getfile(cls)).read_bytes()).hexdigest() == digest
        assert model.config.num_loops == model.model._get_num_loops() == 2
        assert len(model.model.layers) == model.config.num_hidden_layers == 22
        assert not any((model.config.loop_loss_weights, model.config.enable_double_loop_split,
                        model.config.skip_loop_final_norm, model.config.loop_share_kv,
                        model.config.enable_hyper_connection, model.config.enable_depth_attention))
        return model

    @lru_cache(maxsize=4096)
    def _tokens(self, body):
        rendered = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": body}], tokenize=False, add_generation_prompt=True,
            enable_thinking=False,
        )
        assert rendered.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        return self.tokenizer.encode(rendered, add_special_tokens=False)

    def _depth(self, depth):
        if depth not in (1, 2, 3, 4):
            raise ValueError("Unknown pass count")
        self.model.config.num_loops = depth
        assert self.model.model._get_num_loops() == depth

    def _pad(self, token_lists):
        width = max(map(len, token_lists))
        data = [[0] * (width-len(ids)) + list(ids) for ids in token_lists]
        ids = torch.tensor(data, device=self.device)
        lengths = torch.tensor([len(seq) for seq in token_lists], device=self.device)
        mask = torch.arange(width, device=self.device) >= (width - lengths[:, None])
        return ids, mask

    def _forward(self, ids, mask, cache):
        positions = (mask.long().cumsum(-1) - 1).clamp_min(0)[:, -ids.shape[1]:]
        # The release projects all positions. Generation needs just the last one.
        output = self.model.model(input_ids=ids, attention_mask=mask, position_ids=positions,
                                  past_key_values=cache, use_cache=True)
        assert output.past_key_values is cache
        return self.model.lm_head(output.last_hidden_state[:, -1, :]).float()

    @torch.inference_mode()
    def validate(self, output_dir):
        self.validated = False
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        arrays, trace = {}, {}
        # Append the same known answer token rather than sampling from either model.
        probe_tokens = [self._tokens(s) for s in PROBES]
        forced = self.tokenizer.encode("{", add_special_tokens=False)[-1]
        prefill, mask = self._pad(probe_tokens)
        forced_ids = torch.full_like(prefill[:, :1], forced)
        next_mask = torch.cat((mask, torch.ones_like(mask[:, :1])), dim=1)
        for depth in (1, 2, 3, 4):
            self._depth(depth)
            cache = DynamicCache()
            turns = (("prefill", prefill, mask), ("decode", forced_ids, next_mask))
            for phase, ids, attention in turns:
                execution = []
                handles = [layer.register_forward_hook(
                    lambda *_, idx=idx: execution.append(idx)
                ) for idx, layer in enumerate(self.model.model.layers)]
                try:
                    logits = self._forward(ids, attention, cache)
                finally:
                    for handle in handles:
                        handle.remove()
                trace[f"d{depth}_{phase}"] = execution
                assert execution == list(range(22)) * depth
                assert len(cache) == 22 * depth
                assert all(cache.get_seq_length(i) == attention.shape[1] for i in range(len(cache)))
                for i, seq in enumerate(probe_tokens):
                    key = f"p{i}_d{depth}_{phase}"
                    arrays[key + "_actual"] = logits[i].cpu().numpy()
                    native_ids = seq if phase == "prefill" else seq + [forced]
                    native = self.model(torch.tensor([native_ids], device=self.device), use_cache=False)
                    arrays[key + "_native16"] = native.logits[0, -1].cpu().numpy().copy()
                    del native

        # Separate fresh load in FP32 from the BF16 checkpoint; compute unpadded, full-prefix
        # reference logits through its complete CausalLM forward at the untouched default depth.
        # Only one CPU copy (about 16 GB) can coexist with the two fp16 GPU workers.
        with open("/tmp/nanbeige-reference.lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            cpu_model = self._load(torch.float32, "cpu")
            for i, seq in enumerate(probe_tokens):
                for phase, ids in (("prefill", seq), ("decode", seq + [forced])):
                    native = cpu_model(torch.tensor([ids]), use_cache=False)
                    arrays[f"p{i}_d2_{phase}_native32"] = native.logits[0, -1].numpy().copy()
                    del native
            del cpu_model
            gc.collect()
        self._depth(2)
        path = out / "reference-logits.npz"
        np.savez_compressed(path, **arrays)
        checks = summary(path)
        result = dict(repo=REPO, revision=REVISION, gpu=torch.cuda.get_device_name(self.device),
                      visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"), torch=str(torch.__version__),
                      transformers=transformers.__version__, python=platform.python_version(),
                      model_source_sha256=MODEL_CODE_SHA256, config_source_sha256=CONFIG_CODE_SHA256,
                      probes=PROBES, probe_token_ids=probe_tokens, forced_token_id=forced,
                      checks=checks, block_trace=trace, passed=all(r["passed"] for r in checks.values()))
        (out / "reference.json").write_text(json.dumps(result, indent=2) + "\n")
        if not result["passed"]:
            raise RuntimeError("Failed next-token logit check; see reference.json")
        self.validated = True
        return result

    @torch.inference_mode()
    def generate(self, prompts, depth, max_new_tokens):
        if not self.validated:
            raise RuntimeError("A successful precision gate is required")
        if not prompts or max_new_tokens < 1:
            raise ValueError("Empty batch or decoding budget")
        self._depth(depth)
        try:
            return self._batch([self._tokens(p) for p in prompts], max_new_tokens)
        except torch.cuda.OutOfMemoryError:
            if len(prompts) == 1:
                raise
        # Release failed intermediates once outside the exception traceback.
        gc.collect()
        torch.cuda.empty_cache()
        mid = len(prompts) // 2
        return (self.generate(prompts[:mid], depth, max_new_tokens)
                + self.generate(prompts[mid:], depth, max_new_tokens))

    def _batch(self, token_lists, max_new_tokens):
        ids, mask = self._pad(token_lists)
        cache = DynamicCache()
        active = list(range(len(token_lists)))
        emitted = [[] for _ in active]
        results = [None for _ in active]
        for step in range(1, max_new_tokens + 1):
            logits = self._forward(ids, mask, cache)
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Nonfinite next-token logits")
            next_ids = logits.argmax(-1)
            keep = []
            for batch_i, token in enumerate(next_ids.tolist()):
                i = active[batch_i]
                emitted[i].append(token)
                raw = self.tokenizer.decode(emitted[i], skip_special_tokens=False,
                                            clean_up_tokenization_spaces=False, spaces_between_special_tokens=False)
                eos = token == self.tokenizer.eos_token_id
                body = self.tokenizer.decode(emitted[i][:-1], skip_special_tokens=False,
                                             clean_up_tokenization_spaces=False,
                                             spaces_between_special_tokens=False) if eos else raw
                text = body
                line = NONBLANK_LINE.search(text)
                if line:
                    text = text[:line.end()].rstrip("\r\n")
                    stop = "newline"
                elif eos:
                    stop = "eos"
                elif step == max_new_tokens:
                    stop = "limit"
                else:
                    keep.append(batch_i)
                    continue
                results[i] = dict(text=text, raw_decoded=raw, decoded_body=body, token_ids=emitted[i],
                                  stop=stop, prompt_tokens=len(token_lists[i]))
            if not keep:
                break
            indices = torch.tensor(keep, dtype=torch.long, device=self.device)
            if len(keep) != len(active):
                cache.reorder_cache(indices)
                mask = mask.index_select(0, indices)
                active = [active[j] for j in keep]
            ids = next_ids[indices, None]
            mask = torch.cat((mask, torch.ones_like(mask[:, :1])), dim=1)
        return results
