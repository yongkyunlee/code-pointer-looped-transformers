"""Measure one frozen rule on its assigned Kaggle T4, including native-reference checks."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import time
import traceback

import sibling_worker
from design import RULES, depths
import layer_choice

HERE = Path(__file__).resolve().parent
CORPUS_SHA = "fa74443d57433f5951b181526adf25b4c28009abe7443a7384c08ea700039725"
PROMPTS_SHA = "c03da78669f8f3e0762ce0871470310ef163bc338839a72fa9609dc700a3f991"


def read_rows(filename, digest):
    data = (HERE / filename).read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Frozen manifest changed: {filename}")
    return [json.loads(line) for line in data.splitlines()]


def load_panels():
    w4 = read_rows("corpus.jsonl", CORPUS_SHA)
    panel = read_rows("prompts.jsonl", PROMPTS_SHA)
    by_id = {r["id"]: r for r in w4}
    selected = {r["id"] for r in panel if r["source"] == "w4"}
    assert len(by_id) == 320 and len(selected) == 80 and len(panel) == 88
    for row in panel:
        if row["source"] == "w4" and any(row[k] != v for k, v in by_id[row["id"]].items()):
            raise ValueError(f"W4 and generation panel disagree on {row['id']}")
    digit_only = [dict(row, source="w4") for row in w4 if row["id"] not in selected]
    return digit_only, panel, by_id["101-arithmetic-00"]


def rank_digits(adapter, batch, exits):
    """Measure the other 240 W4 prompts at all exits in one depth sweep per batch."""
    import torch

    ids = [row["input_ids"] for row in batch]
    seeds = [row["seed"] for row in batch]
    digit_ids = torch.tensor([row["digit_ids"] for row in batch], device=adapter.device)
    for depth, logits in adapter.sweep(ids, exits, seeds):
        sibling_worker.finite(logits, len(batch))
        top_ids = logits.argmax(-1).tolist()
        digit_logits = logits.gather(1, digit_ids).tolist()
        for row, top, scores in zip(batch, top_ids, digit_logits):
            yield dict(row, depth=depth, top_id=top, digit_logits=scores)


def finite_head_input(module, args):
    """Catch nonfinite normalized hidden states before projection at each measured exit."""
    import torch

    if not torch.isfinite(args[0]).all().item():
        raise FloatingPointError("Nonfinite hidden state reached the vocabulary projection")


def measure(rule, out):
    import torch
    import transformers

    if not Path("/kaggle/working").is_dir() or torch.cuda.device_count() != 1:
        raise RuntimeError("Assign one private-notebook T4 per worker with CUDA_VISIBLE_DEVICES.")
    if "T4" not in torch.cuda.get_device_name(0) or transformers.__version__ != "4.55.0":
        raise RuntimeError("Expected a Kaggle Tesla T4 and transformers==4.55.0.")
    started = time.monotonic()
    exits = depths(rule)
    start, stop = RULES[rule]
    width = stop - start
    if (max(exits) - 1) * width != 762:
        raise ValueError(f"Missing W4 endpoint for rule {rule}")
    model = "llama4" if rule == "llama4" else "regular"
    digit_only, panel, ref_prompt = load_panels()
    adapter = layer_choice.load(rule, "cuda:0")
    tokenizer = adapter.tokenizer
    if not tokenizer.is_fast or tokenizer.eos_token_id is None:
        raise ValueError("Expected a fast checkpoint tokenizer with EOS")
    adapter.model.lm_head.register_forward_pre_hook(finite_head_input)
    backend = tokenizer.backend_tokenizer.to_str().encode()
    (out / f"{rule}-tokenizer.json").write_bytes(backend)

    # One rule per subprocess. Only the requested exit list changes in the pinned
    # 00zv generator; tokenization, greedy decoding, EOS and text decoding are identical.
    sibling_worker.DEPTHS = exits
    groups = sibling_worker.prepare([dict(ref_prompt, source="w4")], tokenizer)
    ref = next(iter(groups.values()))[0]
    if ref["text"] != sibling_worker.REFERENCE_TEXT:
        raise ValueError("Reference prompt mismatch")
    reference = out / f"{rule}-reference.npz"
    validation = adapter.validate_rule(ref["input_ids"], ref["seed"], ref["digit_ids"],
                                       max(exits), reference)
    spec = dict(adapter.spec, depths=exits, blocks_per_pass=width,
                fixed_blocks=8 if model == "llama4" else 16 - width, layer_slice=[start, stop])
    receipt = dict(
        status="validated", rule=rule, model=model, spec=spec, depths=exits,
        validation=validation, reference_prompt_id=ref["id"], validation_prompt_id=ref["id"],
        reference_sha256=sha256(reference.read_bytes()).hexdigest(),
        eos_token_id=tokenizer.eos_token_id, corpus_sha256=CORPUS_SHA, prompts_sha256=PROMPTS_SHA,
        tokenizer_sha256=sha256(backend).hexdigest(),
        environment=dict(python=platform.python_version(), torch=str(torch.__version__),
                         transformers=transformers.__version__, cuda=torch.version.cuda,
                         gpu=torch.cuda.get_device_name(0),
                         cuda_visible_devices=os.environ["CUDA_VISIBLE_DEVICES"],
                         dtype="float16", use_cache=False, add_special_tokens=False),
    )
    checks_path = out / f"{rule}-checks.json"
    sibling_worker.write_json(checks_path, receipt)
    print(f"VALIDATED {rule} {validation}", flush=True)
    digest = sha256()
    seen = set()
    per_exit = Counter()
    pending = out / f"{rule}.jsonl.partial"
    # Process the original 88 rows together, in 00zv's original grouping and order.
    panels = (("generate", panel), ("rank", digit_only))
    with pending.open("wb") as stream, torch.inference_mode():
        for mode, rows in panels:
            for length, group in sorted(sibling_worker.prepare(rows, tokenizer).items()):
                for i in range(0, len(group), 16):
                    batch = group[i:i + 16]
                    records = (sibling_worker.generate(adapter, batch) if mode == "generate"
                               else rank_digits(adapter, batch, exits))
                    for record in records:
                        depth = record["depth"]
                        key = record["id"], depth
                        if key in seen or depth not in exits:
                            raise ValueError(f"Duplicate or unexpected measurement {key}")
                        seen.add(key)
                        per_exit[depth] += 1
                        record.update(rule=rule, model=model, revision=adapter.spec["sha"],
                                      added_calls=(depth - 1) * width)
                        line = (json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n").encode()
                        stream.write(line)
                        digest.update(line)
                    stream.flush()
                print(f"MEASURED {rule} {mode} length {length}: {len(seen)} rows", flush=True)
    if per_exit != {depth: 328 for depth in exits}:
        raise ValueError(f"Incomplete exit counts: {per_exit}")
    pending.replace(out / f"{rule}.jsonl")
    receipt.update(status="complete", rows=len(seen), jsonl_sha256=digest.hexdigest(),
                   elapsed_seconds=time.monotonic() - started)
    sibling_worker.write_json(checks_path, receipt)
    print(f"COMPLETE {rule} {len(seen)} rows {digest.hexdigest()}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rule", choices=RULES)
    parser.add_argument("raw", type=Path)
    args = parser.parse_args()
    args.raw.mkdir(parents=True, exist_ok=True)
    try:
        measure(args.rule, args.raw)
    except Exception:
        failure = dict(status="failed", rule=args.rule, traceback=traceback.format_exc())
        sibling_worker.write_json(args.raw / f"{args.rule}-failure.json", failure)
        sibling_worker.write_json(args.raw / f"{args.rule}-checks.json", failure)
        raise
