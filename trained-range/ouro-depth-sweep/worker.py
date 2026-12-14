"""One private Kaggle GPU worker. Archive first-line continuations and raw states."""
import argparse
import hashlib
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from torch.nn.attention import SDPBackend, sdpa_kernel

from adapters import Adapter, CHECKPOINTS
from prompts import GRID, MAX_NEW_TOKENS, PROMPTS, SEEDS, TRACE_DEPTH, classify


def encode(tok, prompt_id):
    return tok(PROMPTS[prompt_id]["text"], add_special_tokens=False).input_ids


def continuations(engine, sequences, seeds, depth, damped, first_tokens):
    """Reuse dense-prompt logits for token one. Decode at this fixed depth thereafter."""
    tok = engine.tokenizer
    count = len(sequences)
    token_ids = [[] for _ in sequences]
    texts = [""] * count
    stops = ["limit"] * count
    eos = engine.model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
    eos_ids.add(tok.eos_token_id)
    active = list(range(count))
    next_ids = first_tokens
    for step in range(MAX_NEW_TOKENS):
        remaining = []
        for index, token_id in zip(active, next_ids):
            token_ids[index].append(token_id)
            if token_id in eos_ids:
                stops[index] = "eos"
                continue
            text = tok.decode(token_ids[index], skip_special_tokens=False,
                              clean_up_tokenization_spaces=False)
            texts[index] = text.partition("\n")[0]
            if "\n" in text:
                stops[index] = "newline"
            else:
                remaining.append(index)
        if not remaining or step + 1 == MAX_NEW_TOKENS:
            break
        active = remaining
        prefixes = [sequences[i] + token_ids[i] for i in active]
        batch_seeds = [seeds[i] for i in active]
        _, _, logits = next(engine.sweep(prefixes, batch_seeds, [depth], damped=damped))
        if not torch.isfinite(logits).all():
            raise ValueError(f"Non-finite continuation logits at depth {depth}")
        next_ids = logits.argmax(-1).tolist()
    return zip(token_ids, texts, stops)


class Evidence:
    def __init__(self, name, file):
        self.name = name
        self.file = file
        self.states = []
        self.rows = 0

    def record(self, kind, **fields):
        row = dict(kind=kind, model=self.name, **fields)
        if "seed" in fields and self.name != "huginn":
            for seed in SEEDS:
                self.write(dict(row, seed=seed, reused_seed=None if seed == SEEDS[0] else SEEDS[0]))
        else:
            self.write(dict(row, reused_seed=None))

    def write(self, row):
        self.file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        self.rows += 1

    def save_batch(self, tensor):
        if not torch.isfinite(tensor).all():
            raise ValueError("Non-finite state")
        batch = tensor.detach().to(torch.float16).cpu().numpy()
        start = len(self.states)
        self.states.extend(batch)
        return range(start, start + len(batch))


def measure_batch(engine, evidence, name, seed, prompt_ids, sequences, seeds):
    tok = engine.tokenizer
    arms = ("plain", "damped") if name == "qwen" else ("plain",)
    checks = []
    for arm in arms:
        conditions = [dict(prompt_id=pid, seed=seed, arm=arm) for pid in prompt_ids]
        damped = arm == "damped"

        def record_layer(layer, tensor):
            indices = evidence.save_batch(tensor)
            for fields, index in zip(conditions, indices):
                evidence.record("layer", **fields, depth=layer, state_index=index)

        callback = record_layer if name == "qwen" and not damped else None
        first_tokens = {}
        for depth, state, logits in engine.sweep(
                sequences, seeds, range(1, TRACE_DEPTH[name] + 1), damped=damped,
                qwen_layers=callback):
            x = logits.float()
            if not torch.isfinite(x).all():
                raise ValueError(f"Non-finite prompt logits at {depth}")
            best = x.argmax(-1).tolist()
            top2 = x.topk(2, dim=-1).values
            margins = (top2[:, 0] - top2[:, 1]).tolist()
            indices = evidence.save_batch(state)
            if depth in GRID[name]:
                first_tokens[depth] = best
            for fields, index, word, margin in zip(conditions, indices, best, margins):
                evidence.record("trace", **fields, depth=depth, state_index=index, top_id=word,
                                top_text=tok.decode([word], clean_up_tokenization_spaces=False),
                                margin=margin)
        for depth in GRID[name]:
            generations = continuations(engine, sequences, seeds, depth, damped, first_tokens[depth])
            for fields, (ids, text, stop) in zip(conditions, generations):
                label, answer = classify(fields["prompt_id"], text)
                evidence.record("generation", **fields, depth=depth, text=text, token_ids=ids,
                                stop=stop, label=label, answer_key=answer)
                if name == "qwen" and depth == 1:
                    checks.append((fields["prompt_id"], tuple(ids)))
        evidence.file.flush()
        print(name, seed, arm, prompt_ids, "measured", flush=True)
    if name == "qwen":
        n = len(prompt_ids)
        if checks[:n] != checks[n:]:
            raise ValueError("Qwen total passes=1 changed under the damping switch")


@torch.inference_mode()
def run(name, out, batch_size):
    if not torch.cuda.is_available():
        raise RuntimeError("The measurement requires a Kaggle GPU")
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    engine = Adapter.load(name)
    # Each worker sees exactly one logical GPU via CUDA_VISIBLE_DEVICES.
    torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(False)
    prompts = list(PROMPTS)
    prompt_ids_hash = {}
    seeds = SEEDS if name == "huginn" else SEEDS[:1]
    with sdpa_kernel(SDPBackend.MATH), (out / f"{name}.jsonl").open("w", encoding="utf8") as file:
        parity = engine.validate()
        evidence = Evidence(name, file)
        data = [encode(engine.tokenizer, pid) for pid in prompts]
        for prompt_id, ids in zip(prompts, data):
            if not ids:
                raise ValueError(f"Empty tokenizer output for {prompt_id}")
            prompt = PROMPTS[prompt_id]
            digest = hashlib.sha256(prompt["text"].encode()).hexdigest()
            prompt_ids_hash[prompt_id] = digest
            evidence.record("prompt", prompt_id=prompt_id, text=prompt["text"],
                            token_ids=ids, gold=prompt["aliases"][0], sha256=digest)
        for seed in seeds:
            for start in range(0, len(prompts), batch_size):
                end = min(start + batch_size, len(prompts))
                noise_seeds = [seed + 1_000_003 * i for i in range(start, end)]
                measure_batch(engine, evidence, name, seed, prompts[start:end], data[start:end],
                              noise_seeds)
    states = np.stack(evidence.states)
    np.save(out / f"{name}-states.npy", states, allow_pickle=False)
    repo, sha = CHECKPOINTS[name]
    receipt = dict(model=name, repo=repo, revision=sha, gpu=torch.cuda.get_device_name(),
                   torch=str(torch.__version__), transformers=transformers.__version__,
                   python=platform.python_version(), dtype="float16", parity=parity,
                   cuda=torch.version.cuda, batch_size=batch_size, executed_seeds=list(seeds),
                   deterministic_reused=name != "huginn", rows=evidence.rows,
                   state_shape=list(states.shape), grid=GRID[name], trace_depth=TRACE_DEPTH[name],
                   max_new_tokens=MAX_NEW_TOKENS, prompts_sha256=prompt_ids_hash,
                   kaggle_kernel_run_type=os.getenv("KAGGLE_KERNEL_RUN_TYPE"),
                   seconds=time.monotonic() - started)
    (out / f"{name}-receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False))
    print("MEASURED", name, receipt["seconds"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=GRID)
    parser.add_argument("output", type=Path)
    parser.add_argument("--batch-size", type=int, default=20)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    run(args.model, args.output, args.batch_size)
