"""Collect prefix-only readouts from one pinned checkpoint on one Kaggle T4.

Uses the Wave 1 highlighter model-loading, latent-hook and gate conventions.
Costs for a prospective policy are computed separately from collection cost.
"""
import argparse
import gzip
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from huggingface_hub import hf_hub_download
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoModelForCausalLM, AutoTokenizer


CHECKPOINTS = {
    "ouro": ("ByteDance/Ouro-1.4B", "574fa66cb8bf5abdc979642d01cf2b79b16bfab1"),
    "huginn": ("tomg-group-umd/huginn-0125", "bb6621b65e90b6a4b9b29ef88dc83866d450470c"),
    "retro4": ("smcleish/Recurrent-Llama-3.2-train-recurrence-4", "c466903f9ab35d827438d6a3fffcca95c47a5c1e"),
    "retro8": ("smcleish/Recurrent-Llama-3.2-train-recurrence-8", "45f95e3b88202225e9f948db4441a188b38e7d15"),
    "dense": ("smcleish/Llama-3.2-non-recurrent-posttrained", "004e96ace360c1a37c08f4555227136e845087b3"),
}
GRIDS = {
    "ouro": [1, 2, 3, 4],
    "huginn": [1, 2, 4, 8, 16, 24, 32],
    "retro4": [1, 2, 3, 4],
    "retro8": list(range(1, 9)),
    "dense": [4, 8, 12, 16],
}
VALIDATION_PROMPT = "The last digit in 123 is:"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encode(tokenizer, prompt):
    prefix = tokenizer.encode(prompt, add_special_tokens=False)
    digits = []
    for digit in "0123456789":
        combined = tokenizer.encode(prompt + digit, add_special_tokens=False)
        if combined[:-1] != prefix or tokenizer.decode(combined[-1:]) != digit:
            raise ValueError(f"Digit {digit!r} does not tokenize independently after {prompt!r}")
        digits.append(combined[-1])
    assert len(set(digits)) == 10 and prefix
    return torch.tensor([prefix], device="cuda"), digits


def block_groups(name, model):
    if name == "ouro":
        assert model.model.total_ut_steps == 4 and len(model.model.layers) == 24
        return [], model.model.layers, []
    if name == "dense":
        assert len(model.model.layers) == 16
        return [], model.model.layers, []
    stack = model.transformer
    assert model.config.mean_recurrence == GRIDS[name][-1]
    assert not getattr(model.config, "test_time_noise", 0)
    return stack.prelude, stack.core_block, stack.coda


def recurrent_readouts(name, model, ids, seed, depths, reproject_final):
    # Capture raw core outputs at the sampled exits, before any coda normalizations.
    latents = {}
    step = 0

    def save_state(_, args, output):
        nonlocal step
        step += 1
        if step in depths:
            latents[step] = output.detach().clone()

    handle = model.transformer.core_block[-1].register_forward_hook(save_state)
    torch.manual_seed(seed)
    try:
        final = model(ids, num_steps=depths[-1], use_cache=False).logits[0, -1].float()
    finally:
        handle.remove()
    assert step == depths[-1] and list(latents) == depths
    positions = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0)
    for depth in depths:
        latent = latents[depth]
        if depth == depths[-1] and not reproject_final:
            logits = final
        elif name == "huginn":
            logits = model.predict_from_latents(latent).logits[0, -1]
        else:
            # These retrofits differ from Huginn. Their normal forward uses
            # Llama rotary embeddings and passes the raw core state into the coda.
            freqs = model.rotary_emb(latent, positions)
            state = latent
            for i, block in enumerate(model.transformer.coda, 1):
                state = block(state, freqs, torch.tensor(-i, dtype=torch.long), None, None)
            logits = model.lm_head(model.transformer.ln_f(state))[0, -1]
        yield depth, latent[0, -1], logits.float(), None


def readouts(name, model, ids, seed, reproject_final=False):
    depths = GRIDS[name]
    if name == "ouro":
        _, states, hazards = model.model(input_ids=ids, use_cache=False)
        assert len(states) == len(hazards) == len(depths)
        hazards = torch.cat(hazards, dim=-1)[0, -1].float().sigmoid()
        gate = 1 - (1 - hazards).cumprod(0)
        gate[-1] = 1  # native terminal loop receives all residual mass
        for i, depth in enumerate(depths):
            logits = model.lm_head(states[i])[0, -1]
            yield depth, states[i][0, -1], logits.float(), float(gate[i])
        return
    if name != "dense":
        yield from recurrent_readouts(name, model, ids, seed, depths, reproject_final)
        return

    # HF hidden_states[-1] has already undergone the final normalization.
    # Hook the block itself to keep state-change measurements in one coordinate system.
    states = {}

    def save(depth):
        def capture(_, args, output):
            states[depth] = output
        return capture

    hooks = [model.model.layers[d - 1].register_forward_hook(save(d)) for d in depths]
    try:
        model.model(input_ids=ids, use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    for depth in depths:
        hidden = states[depth]
        logits = model.lm_head(model.model.norm(hidden))[0, -1]
        yield depth, hidden[0, -1], logits.float(), None


def reference(name, model, ids, seed, depth):
    torch.manual_seed(seed)
    if name == "ouro":
        original = model.model.total_ut_steps
        try:
            model.model.total_ut_steps = depth
            return model(ids, use_cache=False, exit_at_step=depth - 1).logits[0, -1].float()
        finally:
            model.model.total_ut_steps = original
    if name != "dense":
        return model(ids, num_steps=depth, use_cache=False).logits[0, -1].float()
    # Independent native truncated forward including its own final norm and head.
    layers = model.model.layers
    config = model.config
    try:
        model.model.layers = torch.nn.ModuleList(list(layers[:depth]))
        config.num_hidden_layers = depth
        return model(ids, use_cache=False).logits[0, -1].float()
    finally:
        model.model.layers = layers
        config.num_hidden_layers = len(layers)


def validate(name, model, tokenizer, evidence):
    ids, _ = encode(tokenizer, VALIDATION_PROMPT)
    checks = []
    vectors = {}
    prelude, core, coda = block_groups(name, model)
    depths = GRIDS[name]
    for depth, _, logits, _ in readouts(name, model, ids, 9173, reproject_final=True):
        if depth not in (depths[0], depths[-1]):
            continue
        count = 0

        def count_block(*unused):
            nonlocal count
            count += 1

        hooks = [m.register_forward_hook(count_block) for m in [*prelude, *core, *coda]]
        try:
            native = reference(name, model, ids, 9173, depth)
        finally:
            for hook in hooks:
                hook.remove()
        per_depth = 1 if name == "dense" else len(core)
        assert count == len(prelude) + depth * per_depth + len(coda)
        vectors[f"native_{depth}"] = native.detach().cpu().numpy().copy()
        vectors[f"readout_{depth}"] = logits.detach().cpu().numpy().copy()
        assert torch.isfinite(native).all() and torch.isfinite(logits).all()
        torch.testing.assert_close(logits, native, rtol=0.001, atol=0.002)
        top1 = int(native.argmax()) == int(logits.argmax())
        assert top1
        checks.append(dict(depth=depth, max_abs_error=float((logits - native).abs().max()),
                           top1_matches=top1, native_blocks=count, passed=True))
    np.savez_compressed(evidence, **vectors)
    return checks


@torch.inference_mode()
def run(name, corpus, out):
    started = time.monotonic()
    assert Path("/kaggle/working").is_dir() and torch.cuda.device_count() == 1
    gpu = torch.cuda.get_device_name(0)
    assert "T4" in gpu
    repo, sha = CHECKPOINTS[name]
    tokenizer = AutoTokenizer.from_pretrained(repo, revision=sha, use_fast=True)
    opts = {}
    if name in {"dense", "ouro"}:
        opts["attn_implementation"] = "eager" if name == "ouro" else "sdpa"
    model = AutoModelForCausalLM.from_pretrained(
        repo, revision=sha, code_revision=sha, trust_remote_code=name != "dense",
        use_safetensors=True, torch_dtype=torch.float16, device_map={"": "cuda:0"}, **opts,
    ).eval().requires_grad_(False)
    assert model.get_input_embeddings().weight.dtype == torch.float16
    # Some custom configurations omit the optional Transformers provenance field.
    # Verify the hub snapshot path independently even when that field is missing.
    config_path = Path(hf_hub_download(repo, "config.json", revision=sha, local_files_only=True))
    assert config_path.parent.name == sha
    config_sha = getattr(model.config, "_commit_hash", None)
    assert config_sha is None or config_sha == sha
    torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(False)
    prelude, core, coda = block_groups(name, model)
    per_depth = 1 if name == "dense" else len(core)
    cases = [json.loads(line) for line in corpus.read_text().splitlines()]
    rows = out / f"{name}.jsonl.gz"
    partial = out / f"{name}.partial.gz"
    with sdpa_kernel(SDPBackend.MATH), gzip.open(partial, "wt", encoding="utf-8") as stream:
        evidence = out / f"{name}.validation.npz"
        checks = validate(name, model, tokenizer, evidence)
        print(name, "validated", checks, flush=True)
        for i, case in enumerate(cases):
            ids, digits = encode(tokenizer, case["prompt"])
            previous = None
            exits = []
            for depth, state, logits, gate in readouts(name, model, ids, case["seed"]):
                assert torch.isfinite(logits).all()
                current = state.float()
                change = None
                if previous is not None:
                    change = float((current - previous).norm() / previous.norm().clamp_min(1e-12))
                exits.append(dict(depth=depth, digit_logits=logits[digits].tolist(),
                                  raw_top=int(logits.argmax()), state_change=change, gate=gate))
                previous = current
            row = dict(**case, prompt_ids=ids[0].tolist(), digit_ids=digits, exits=exits)
            stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
            if i == 0 or (i + 1) % 20 == 0:
                print(name, "measured", i + 1, "/", len(cases), flush=True)
    partial.replace(rows)
    meta = dict(name=name, repo=repo, revision=sha, tokenizer_revision=sha, code_revision=sha,
                gpu=gpu, dtype="float16", torch=str(torch.__version__), transformers=transformers.__version__,
                depths=GRIDS[name], prelude=len(prelude), per_depth=per_depth, coda=len(coda),
                config_sha256=sha256(config_path), validation_sha256=sha256(evidence),
                validation=checks, validation_prompt=VALIDATION_PROMPT, validation_seed=9173,
                records=len(cases), corpus_sha256=sha256(corpus), rows_sha256=sha256(rows),
                source_sha256=sha256(Path(__file__)), seconds=time.monotonic() - started)
    (out / f"{name}.meta.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=CHECKPOINTS)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    run(args.model, args.corpus, args.out)
