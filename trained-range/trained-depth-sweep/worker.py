"""Measure one checkpoint on its assigned Kaggle T4 and write auditable, per-prompt rows."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import time
import traceback

import corpus
import mcleish


def atomic_json(path, value):
    temporary = path.with_suffix(".json.partial")
    temporary.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n")
    temporary.replace(path)


def prepare(rows, tokenizer):
    groups = defaultdict(list)
    for row in rows:
        prefix = tokenizer.encode(row["text"], add_special_tokens=False)
        if not prefix:
            raise ValueError(f"Empty prefix at {row['id']}")
        digit_ids = []
        for digit in range(10):
            encoded = tokenizer.encode(row["text"] + str(digit), add_special_tokens=False)
            if len(encoded) != len(prefix) + 1 or encoded[:-1] != prefix:
                raise ValueError(f"{row['id']}: digit {digit} isn't one appended token")
            digit_ids.append(encoded[-1])
        if len(set(digit_ids)) != 10:
            raise ValueError(f"Digit token collision at {row['id']}")
        groups[row["seed"], len(prefix)].append(dict(**row, input_ids=prefix, digit_ids=digit_ids))
    return groups


def measure(name, out):
    import torch
    import transformers
    if name in mcleish.MODELS:
        module = mcleish
    else:
        import contrasts as module
    spec = module.MODELS[name]
    if torch.cuda.device_count() != 1 or "T4" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Assign exactly one Kaggle T4 to this process with CUDA_VISIBLE_DEVICES.")
    device = "cuda:0"
    checks = out / (name + "-checks.json")
    rows_path = out / (name + ".jsonl")
    partial = out / (name + ".jsonl.partial")
    start = time.monotonic()
    rows = corpus.build()
    receipt = dict(
        status="running", model=name, spec=spec,
        corpus_sha256=sha256(corpus.jsonl_bytes()).hexdigest(),
        environment=dict(
            python=platform.python_version(), torch=str(torch.__version__),
            transformers=transformers.__version__, cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(0), total_gpu_bytes=torch.cuda.get_device_properties(0).total_memory,
            cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), dtype="float16",
            use_cache=False, add_special_tokens=False,
        ),
    )
    atomic_json(checks, receipt)
    adapter = module.load(name, device)
    groups = prepare(rows, adapter.tokenizer)
    first = next(iter(groups.values()))[0]
    with torch.inference_mode():
        receipt["validation_prompt_id"] = first["id"]
        receipt["validation"] = adapter.validate(
            torch.tensor([first["input_ids"]], device=device), first["seed"]
        )
    print(f"VALIDATED {name} {json.dumps(receipt['validation'], allow_nan=False)}", flush=True)
    batches = 0
    row_count = 0
    digest = sha256()
    with partial.open("wb") as stream, torch.inference_mode():
        for (seed, _), group in sorted(groups.items()):
            for start_index in range(0, len(group), 16):
                batch = group[start_index:start_index + 16]
                ids = torch.tensor([item["input_ids"] for item in batch], device=device)
                digit_ids = torch.tensor([item["digit_ids"] for item in batch], device=device)
                depths_seen = set()
                for depth, logits in adapter.sweep(ids, spec["depths"], seed):
                    if depth in depths_seen or depth not in spec["depths"]:
                        raise ValueError(f"Unexpected or duplicate exit {depth} for {name}")
                    depths_seen.add(depth)
                    if logits.ndim != 2 or logits.shape[0] != len(batch):
                        raise ValueError(f"Invalid vocabulary logits shape {tuple(logits.shape)}")
                    finite = torch.isfinite(logits).all(dim=-1)
                    if not finite.all().item():
                        bad_rows = [item["id"] for item, ok in zip(batch, finite.tolist()) if not ok]
                        raise FloatingPointError(f"{name} depth {depth} nonfinite logits on {bad_rows}")
                    top = logits.argmax(-1).tolist()
                    digits = logits.gather(1, digit_ids).float().tolist()
                    for item, top_id, scores in zip(batch, top, digits):
                        record = dict(**item, model=name, revision=spec["sha"], depth=depth,
                                      digit_logits=scores, top_id=top_id)
                        data = (json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n").encode()
                        stream.write(data)
                        digest.update(data)
                        row_count += 1
                if depths_seen != set(spec["depths"]):
                    raise ValueError(f"{name} missed depths on {batch[0]['id']}: {depths_seen}")
                batches += 1
                if batches == 1 or batches % 10 == 0:
                    print(f"MEASURED {name} batch {batches}, {row_count} rows", flush=True)
    if row_count != len(rows) * len(spec["depths"]):
        raise ValueError(f"{name} wrote {row_count} unexpected rows")
    partial.replace(rows_path)
    receipt.update(status="complete", batches=batches, rows=row_count, jsonl_sha256=digest.hexdigest(),
                   elapsed_seconds=time.monotonic() - start)
    atomic_json(checks, receipt)
    (out / (name + "-failure.json")).unlink(missing_ok=True)
    print(f"COMPLETE {name} {row_count} rows {digest.hexdigest()}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("raw_dir", type=Path)
    args = parser.parse_args()
    if not Path("/kaggle/working").is_dir():
        parser.error("Model workers run in the private Kaggle notebook.")
    out = args.raw_dir
    out.mkdir(parents=True, exist_ok=True)
    try:
        measure(args.model, out)
    except Exception as exc:
        failure = dict(status="failed", model=args.model, error=str(exc), traceback=traceback.format_exc())
        atomic_json(out / (args.model + "-failure.json"), failure)
        # If a retry fails, an earlier success receipt must never certify the failed attempt.
        atomic_json(out / (args.model + "-checks.json"), failure)
        raise


if __name__ == "__main__":
    main()
