"""Measure one pinned checkpoint on a single Kaggle T4. Each forward is unpadded."""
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
    "qwen": ("Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323"),
    "retro": ("smcleish/Recurrent-Llama-3.2-train-recurrence-4", "c466903f9ab35d827438d6a3fffcca95c47a5c1e"),
    "dense": ("smcleish/Llama-3.2-non-recurrent-posttrained", "004e96ace360c1a37c08f4555227136e845087b3"),
    "huginn": ("tomg-group-umd/huginn-0125", "bb6621b65e90b6a4b9b29ef88dc83866d450470c"),
}
OUROS = {"ouro", "ouro26"}
RECURRENT_CODA = {"retro", "huginn"}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n")


class BlockCounter:
    """Count forward hooks on the actual decoder blocks, excluding heads and norms."""
    def __init__(self, blocks):
        self.calls = 0
        self.handles = [block.register_forward_hook(self.count) for block in blocks]

    def count(self, module, args, result):
        self.calls += 1

    def close(self):
        for handle in self.handles:
            handle.remove()


def architecture(name, model):
    if name in RECURRENT_CODA:
        stack = model.transformer
        base = len(stack.prelude) + len(stack.coda)
        per = len(stack.core_block)
        return (list(range(1, model.config.mean_recurrence + 1)), base, per,
                [*stack.prelude, *stack.core_block, *stack.coda])
    blocks = model.model.layers
    if name in OUROS:
        return list(range(1, model.model.total_ut_steps + 1)), 0, len(blocks), blocks
    return [len(blocks) * i // 4 for i in (1, 2, 3, 4)], 0, 1, blocks


def check_native(measured, native):
    torch.testing.assert_close(measured, native, rtol=0.001, atol=0.002)
    return (measured - native).abs().max().item()


def native_at(model, ids, depth, seed):
    # Same initial latent sample and stochastic trajectory at every tested depth.
    torch.manual_seed(seed)
    return model(ids, num_steps=depth, use_cache=False).logits[0].float()


def readouts(name, model, ids, seed, depths, counter, controls, check_intermediate):
    """Return native reference logits, optional exit CDF, and one logits matrix at a time."""
    counter.calls = 0
    torch.manual_seed(seed)
    if name in OUROS:
        _, states, hazards = model.model(input_ids=ids, use_cache=False)
        controls["executed_blocks"] = [counter.calls]
        assert len(states) == len(hazards) == len(depths)
        gate = 1 - (1 - torch.cat(hazards, dim=-1)[0].float().sigmoid()).cumprod(-1)
        gate[:, -1] = 1  # the released model assigns residual exit mass to the final loop
        native = model(ids, use_cache=False, exit_at_step=depths[-1]-1).logits[0].float()
        return native, gate, (model.lm_head(state)[0].float() for state in states)

    if name == "retro":
        native = native_at(model, ids, depths[-1], seed)
        controls["executed_blocks"] = []

        def fixed_depths():
            for depth in depths:
                counter.calls = 0
                logits = native_at(model, ids, depth, seed)
                controls["executed_blocks"].append(counter.calls)
                yield logits

        return native, None, fixed_depths()

    if name == "huginn":
        # The final core block's output precedes ln_f and the native coda.
        # Project each cached latent separately to avoid storing 32 vocabulary matrices.
        latents = []

        def save_state(module, inputs, output):
            latents.append(output.detach().clone())

        handle = model.transformer.core_block[-1].register_forward_hook(save_state)
        try:
            native = native_at(model, ids, depths[-1], seed)
        finally:
            handle.remove()
        controls["executed_blocks"] = [counter.calls]
        assert len(latents) == len(depths)

        def projected_latents():
            for depth, latent in zip(depths, latents):
                logits = model.predict_from_latents(latent).logits[0].float()
                if check_intermediate and depth in (1, 16):
                    error = check_native(logits, native_at(model, ids, depth, seed))
                    controls["intermediate_native_max_errors"][str(depth)] = error
                yield logits

        return native, None, projected_latents()

    result = model(ids, output_hidden_states=True, use_cache=False)
    controls["executed_blocks"] = [counter.calls]
    native = result.logits[0].float()

    def lens():
        for depth in depths:
            state = result.hidden_states[depth]
            if depth < depths[-1]:
                state = model.model.norm(state)
            yield model.lm_head(state)[0].float()

    return native, None, lens()


def tokenize(case, tokenizer):
    text, answer = case["text"], case["answer"]
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    if answer is None:
        return encoded, None, None
    assert len(answer) == 1 and text.endswith(answer), case["id"]
    prefix = tokenizer(text[:-1], add_special_tokens=False).input_ids
    assert prefix == encoded.input_ids[:-1] and prefix, case["id"]
    assert tuple(encoded.offset_mapping[-1]) == (len(text) - 1, len(text)), case["id"]
    assert tokenizer.decode([encoded.input_ids[-1]]) == answer, case["id"]
    return encoded, len(prefix) - 1, encoded.input_ids[-1]


def measure(case, name, model, tokenizer, depths, base, per, counter, check_intermediate):
    encoded, answer_pos, gold = tokenize(case, tokenizer)
    ids = torch.tensor([encoded.input_ids], device="cuda")
    controls = {"intermediate_native_max_errors": {}}
    native, gate, matrices = readouts(name, model, ids, case["seed"], depths, counter,
                                      controls, check_intermediate)
    final = native.softmax(-1)
    tops, distances = [], []
    for logits in matrices:
        probabilities = logits.softmax(-1)
        tops.append(probabilities.argmax(-1).tolist())
        distances.append(((probabilities - final).abs().sum(-1) * 0.5).tolist())
    assert len(tops) == len(depths)
    controls["native_max_error"] = check_native(logits, native)
    # The TV reference is the independently read native final distribution. The
    # settle rule requires exactly the same final top prediction and final TV=0.
    assert tops[-1] == final.argmax(-1).tolist() and max(distances[-1]) == 0
    expected_calls = [base + per*d for d in (depths if name == "retro" else [depths[-1]])]
    assert controls["executed_blocks"] == expected_calls
    gate = gate.tolist() if gate is not None else None
    tokens = []
    for i, (token_id, (start, end)) in enumerate(zip(encoded.input_ids, encoded.offset_mapping)):
        tokens.append(dict(id=token_id, start=start, end=end, top=[x[i] for x in tops],
                           tv=[x[i] for x in distances], gate=gate[i] if gate is not None else None))
    return dict(**case, tokens=tokens, answer_pos=answer_pos, gold=gold, **controls)


@torch.inference_mode()
def run(name, corpus, out):
    started = time.monotonic()
    repo, sha = MODELS[name]
    props = torch.cuda.get_device_properties(0)
    assert "T4" in props.name and torch.cuda.device_count() == 1, "Assign this worker one T4"
    readout = ("loop" if name in OUROS | RECURRENT_CODA else "quarter-depth normalized logit lens")
    tokenizer = AutoTokenizer.from_pretrained(repo, revision=sha, use_fast=True)
    assert tokenizer.is_fast
    opts = {}
    if name not in RECURRENT_CODA:
        opts["attn_implementation"] = "eager" if name in OUROS else "sdpa"
    model = AutoModelForCausalLM.from_pretrained(
        repo, revision=sha, code_revision=sha, trust_remote_code=name in OUROS | RECURRENT_CODA,
        use_safetensors=True, torch_dtype=torch.float16, device_map={"": "cuda:0"}, **opts,
    ).eval()
    assert not getattr(model.config, "_commit_hash", None) or model.config._commit_hash == sha
    torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(False)
    depths, base, per, blocks = architecture(name, model)
    counter = BlockCounter(blocks)
    partial = out / (name + ".partial.gz")
    rows = out / (name + ".jsonl.gz")
    seen_seeds = set()
    n = 0
    with sdpa_kernel(SDPBackend.MATH), gzip.open(partial, "wt", encoding="utf-8") as stream:
        for line in corpus.read_text().splitlines():
            case = json.loads(line)
            if case["split"] == "calibration" and name not in OUROS:
                continue
            row = measure(case, name, model, tokenizer, depths, base, per, counter,
                          check_intermediate=case["seed"] not in seen_seeds)
            stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
            seen_seeds.add(case["seed"])
            n += 1
            if n == 1 or n % 20 == 0:
                print(name, n, case["id"], round(time.monotonic() - started, 1), flush=True)
    counter.close()
    partial.replace(rows)
    dump(out / (name + ".meta.json"), dict(
        name=name, repo=repo, revision=sha, tokenizer_revision=sha, code_revision=sha,
        gpu=props.name, bytes_total=props.total_memory, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        torch=str(torch.__version__), transformers=transformers.__version__, dtype="float16",
        depths=depths, fixed_blocks=base, blocks_per_depth=per, readout=readout, records=n,
        corpus_sha256=sha256(corpus), source_sha256=sha256(Path(__file__)), rows_sha256=sha256(rows),
        seeds=sorted(seen_seeds), seconds=time.monotonic()-started,
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    try:
        run(args.model, args.corpus, args.out)
    except torch.cuda.OutOfMemoryError as exc:
        if args.model != "ouro26":
            raise
        repo, sha = MODELS[args.model]
        props = torch.cuda.get_device_properties(0)
        dump(args.out / "ouro26.oom.json", dict(name=args.model, repo=repo, revision=sha,
             gpu=props.name, bytes_total=props.total_memory, error="cuda_out_of_memory", detail=str(exc)))
        raise SystemExit(77) from exc
