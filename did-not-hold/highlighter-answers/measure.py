"""One Kaggle T4 worker. Use the original highlighter pins and untrained dense logit lens."""
import argparse
import gzip
import hashlib
import json
import time
from pathlib import Path

import torch
import transformers
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoModelForCausalLM, AutoTokenizer


MODELS = {
    "ouro": ("ByteDance/Ouro-1.4B", "574fa66cb8bf5abdc979642d01cf2b79b16bfab1"),
    "ouro26": ("ByteDance/Ouro-2.6B", "1ed04250da1a9936042725d302e81c8fa2ab5abd"),
    "retro": ("smcleish/Recurrent-Llama-3.2-train-recurrence-4", "c466903f9ab35d827438d6a3fffcca95c47a5c1e"),
    "dense": ("smcleish/Llama-3.2-non-recurrent-posttrained", "004e96ace360c1a37c08f4555227136e845087b3"),
}
OUROS = {"ouro", "ouro26"}
BATCH_SIZE = 8
MAX_NEW = 6
NOISE_POSITIONS = 256


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class DepthModel:
    def __init__(self, name):
        self.name = name
        repo, revision = MODELS[name]
        self.tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision, use_fast=True)
        attention = {} if name == "retro" else {
            "attn_implementation": "eager" if name in OUROS else "sdpa"
        }
        self.net = AutoModelForCausalLM.from_pretrained(
            repo, revision=revision, code_revision=revision, trust_remote_code=name != "dense",
            use_safetensors=True, torch_dtype=torch.float16, device_map={"": "cuda:0"}, **attention,
        ).eval().requires_grad_(False)
        assert self.net.config._commit_hash == revision
        assert self.net.get_input_embeddings().weight.dtype == torch.float16
        self.depths = [1, 2, 3, 4]
        self.initial = {}
        if name == "retro":
            t = self.net.transformer
            assert (len(t.prelude), len(t.core_block), len(t.coda)) == (4, 6, 4)
            assert self.net.config.test_time_noise == 0 and self.net.config.mean_recurrence == 4
            self.layers = [*t.prelude, *t.core_block, *t.coda]
            self.blocks = {d: 8 + 6 * d for d in self.depths}
        else:
            self.layers = list(self.net.model.layers)
            if name in OUROS:
                assert self.net.model.total_ut_steps == 4
                self.blocks = {d: len(self.layers) * d for d in self.depths}
            else:
                assert len(self.layers) == 16
                self.depths = [4, 8, 12, 14, 16]
                self.blocks = {d: d for d in self.depths}

    def initial_states(self, seeds, width):
        if width > NOISE_POSITIONS:
            raise ValueError("Prompt plus generation exceeds registered noise table.")
        for seed in set(seeds) - self.initial.keys():
            # A fixed-size RNG draw preserves each position across lengths and batch order.
            torch.cuda.manual_seed(seed)
            w = self.net.get_input_embeddings().weight
            self.initial[seed] = self.net.initialize_state(w.new_empty((1, NOISE_POSITIONS, w.shape[1])))[0]
        return torch.stack([self.initial[seed][:width] for seed in seeds])

    def logits(self, ids, last, seeds, depth):
        m = self.net
        if self.name == "retro":
            init = self.initial_states(seeds, ids.shape[1])
            output = m(ids, input_states=init, num_steps=depth, use_cache=False)
        elif self.name in OUROS:
            original = m.model.total_ut_steps
            try:
                m.model.total_ut_steps = depth
                output = m(ids, use_cache=False, exit_at_step=depth-1)
            finally:
                m.model.total_ut_steps = original
        else:
            # Evaluate the normalized hidden state of a dense model at a chosen layer.
            # Truncating here lets the same ordinary logit lens generate each next token.
            original = m.config.num_hidden_layers
            try:
                m.config.num_hidden_layers = depth
                output = m(ids, use_cache=False)
            finally:
                m.config.num_hidden_layers = original
        logits = output.logits[last].float()
        if not torch.isfinite(logits).all():
            raise ArithmeticError("Non-finite prediction logits")
        return logits

    def reference(self, ids, last, seeds, depth):
        """Independent fp16 readout of the same final-position vocabulary logits."""
        m = self.net
        if self.name in OUROS:
            _, hidden, _ = m.model(input_ids=ids, use_cache=False)
            return m.lm_head(hidden[depth-1])[last].float()
        if self.name == "dense":
            output = m.model(input_ids=ids, output_hidden_states=True, use_cache=False)
            h = output.hidden_states[depth]
            if depth < len(self.layers):
                h = m.model.norm(h)
            return m.lm_head(h)[last].float()

        # Replay RavenForCausalLM.forward explicitly with the identical noise table.
        # This Llama retrofit feeds the raw final core state straight into the coda.
        t = m.transformer
        emb = t.wte(ids) * m.emb_scale
        pos = torch.arange(ids.shape[1], device=ids.device)[None, :]
        freqs = m.rotary_emb(emb, pos)
        block_index = torch.tensor(-1, dtype=torch.long)
        for block in t.prelude:
            block_index += 1
            emb = block(emb, freqs, block_index, None, None)
        h = self.initial_states(seeds, ids.shape[1])
        for step in range(depth):
            h, block_index = m.core_block_forward(h, emb, freqs, None, None, block_index, step)
        for index, block in enumerate(t.coda, 1):
            h = block(h, freqs, torch.tensor(-index), None, None)
        return m.lm_head(t.ln_f(h))[last].float()


def pack(sequences):
    # Only future positions are padded. Causal attention makes them invisible at 'last'.
    lengths = [len(s) for s in sequences]
    width = max(lengths)
    ids = torch.tensor([s + [0] * (width - len(s)) for s in sequences], device="cuda")
    last = (torch.arange(len(sequences), device="cuda"), torch.tensor(lengths, device="cuda") - 1)
    return ids, last


def prefill(model, sequences, cases, control_ids):
    ids, last = pack(sequences)
    seeds = [case["seed"] for case in cases]
    checked = [i for i, case in enumerate(cases) if case["id"] in control_ids]
    logits = {}
    controls = []
    for depth in model.depths:
        calls = []
        hooks = [layer.register_forward_hook(lambda *_: calls.append(1)) for layer in model.layers] if checked else []
        try:
            logits[depth] = model.logits(ids, last, seeds, depth)
        finally:
            for hook in hooks:
                hook.remove()
        if checked:
            assert len(calls) == model.blocks[depth], (model.name, depth, len(calls))
            reference = model.reference(ids, last, seeds, depth)
            for i in checked:
                tested, native = logits[depth][i], reference[i]
                torch.testing.assert_close(tested, native, rtol=0.001, atol=0.002)
                match = tested.argmax().item() == native.argmax().item()
                assert match
                controls.append(dict(id=cases[i]["id"], seed=seeds[i], depth=depth,
                                     max_abs=(tested-native).abs().max().item(), top1_match=match,
                                     executed_blocks=len(calls)))
    return logits, controls


def measure_batch(model, cases, control_ids):
    tok = model.tokenizer
    prompts = [tok.encode(c["prompt"], add_special_tokens=False) for c in cases]
    prefix, controls = prefill(model, prompts, cases, control_ids)
    final = prefix[model.depths[-1]].softmax(-1)
    eos = tok.eos_token_id
    assert isinstance(eos, int)
    decode = lambda ids: tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    rows = []
    for depth in model.depths:
        logits = prefix[depth]
        tv = (logits.softmax(-1) - final).abs().sum(-1).mul(0.5).tolist()
        generated = [[token] for token in logits.argmax(dim=-1).tolist()]
        for _ in range(MAX_NEW - 1):
            active = [i for i, g in enumerate(generated) if g[-1] != eos]
            if not active:
                break
            ids, last = pack([prompts[i] + generated[i] for i in active])
            step = model.logits(ids, last, [cases[i]["seed"] for i in active], depth)
            for i, token in zip(active, step.argmax(-1).tolist()):
                generated[i].append(token)
        for i, case in enumerate(cases):
            tokens = generated[i]
            ended = tokens[-1] == eos
            rows.append(dict(id=case["id"], seed=case["seed"], category=case["category"],
                             model=model.name, depth=depth, blocks=model.blocks[depth],
                             prompt_ids=prompts[i], generated_ids=tokens,
                             generated_text=decode(tokens[:-1] if ended else tokens), eos=ended,
                             first_token_id=tokens[0], first_token=decode(tokens[:1]), first_tv=tv[i]))
    return rows, controls


@torch.inference_mode()
def run(name, corpus, out):
    if not Path("/kaggle/working").is_dir() or torch.cuda.device_count() != 1:
        raise RuntimeError("Assign one Kaggle GPU to this worker using CUDA_VISIBLE_DEVICES.")
    gpu = torch.cuda.get_device_name(0)
    assert "T4" in gpu
    start = time.monotonic()
    torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(False)
    model = DepthModel(name)
    cases = [json.loads(line) for line in corpus.read_text().splitlines()]
    control_ids = {next(c["id"] for c in cases if c["seed"] == seed) for seed in {c["seed"] for c in cases}}
    out.mkdir(parents=True, exist_ok=True)
    rows_path = out / f"{name}.jsonl.gz"
    partial = out / f"{name}.partial.gz"
    controls = []
    n = 0
    with gzip.open(partial, "wt", encoding="utf-8") as stream, sdpa_kernel(SDPBackend.MATH):
        for start_idx in range(0, len(cases), BATCH_SIZE):
            batch = cases[start_idx:start_idx+BATCH_SIZE]
            rows, checks = measure_batch(model, batch, control_ids)
            for row in rows:
                stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
            controls.extend(checks)
            n += len(rows)
            print(name, start_idx + len(batch), "/", len(cases), round(time.monotonic()-start, 1), flush=True)
    partial.replace(rows_path)
    repo, revision = MODELS[name]
    meta = dict(model=name, repo=repo, revision=revision, code_revision=revision, tokenizer_revision=revision,
                dtype="float16", gpu=gpu, torch=str(torch.__version__), transformers=transformers.__version__,
                depths=model.depths, blocks=model.blocks, records=n, controls=controls,
                batch_size=BATCH_SIZE, max_new_tokens=MAX_NEW, eos_token_id=model.tokenizer.eos_token_id,
                noise_positions=NOISE_POSITIONS if name == "retro" else None,
                rows_sha256=sha256(rows_path), corpus_sha256=sha256(corpus), source_sha256=sha256(Path(__file__)),
                seconds=time.monotonic()-start, peak_allocated_bytes=torch.cuda.max_memory_allocated())
    (out / f"{name}.meta.json").write_text(json.dumps(meta, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    run(a.model, a.corpus, a.out)
