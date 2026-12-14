"""Generate unrestricted greedy continuations for one checkpoint on its assigned Kaggle T4."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import time
import traceback

import mcleish

SOURCE = Path(__file__).resolve().parent
DEPTHS = (1, 2, 8, 32, 128)
LIMIT = 8
REFERENCE_TEXT = "Last digit of 17 + 28 =5. Last digit of 33 + 37 ="


def write_json(path, value):
    pending = path.with_suffix(".partial.json")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def prepare(rows, tokenizer):
    groups = defaultdict(list)
    for row in rows:
        prefix = tokenizer.encode(row["text"], add_special_tokens=False)
        if not prefix or len(prefix) + LIMIT > 512:
            raise ValueError(f"Invalid prefix length for {row['id']}")
        digits = []
        if row["source"] == "w4":
            for digit in range(10):
                joined = tokenizer.encode(row["text"] + str(digit), add_special_tokens=False)
                if len(joined) != len(prefix) + 1 or joined[:-1] != prefix:
                    raise ValueError(f"Invalid candidate token for {row['id']} digit {digit}")
                digits.append(joined[-1])
            if len(set(digits)) != 10:
                raise ValueError("Digit token collision")
        groups[len(prefix)].append(dict(**row, input_ids=prefix, digit_ids=digits))
    return groups


def finite(logits, batch_size):
    import torch
    if logits.ndim != 2 or logits.shape[0] != batch_size or not torch.isfinite(logits).all().item():
        raise ValueError(f"Invalid logits, shape {tuple(logits.shape)}")


def generate(adapter, batch):
    """Share only the prompt forward across depths; each exit generates its own continuation."""
    tokenizer = adapter.tokenizer
    prefixes = [row["input_ids"] for row in batch]
    seeds = [row["seed"] for row in batch]
    first = {}
    for depth, logits in adapter.sweep(prefixes, DEPTHS, seeds):
        finite(logits, len(batch))
        scores = [row_logits[row["digit_ids"]].tolist() if row["digit_ids"] else []
                  for row, row_logits in zip(batch, logits)]
        first[depth] = (logits.argmax(-1).tolist(), scores)
    if set(first) != set(DEPTHS):
        raise ValueError("Missing depth")
    for depth, (first_ids, digit_logits) in first.items():
        generated = [[token] for token in first_ids]
        for _ in range(1, LIMIT):
            active = [i for i, tokens in enumerate(generated) if tokens[-1] != tokenizer.eos_token_id]
            if not active:
                break
            inputs = [prefixes[i] + generated[i] for i in active]
            for _, logits in adapter.sweep(inputs, [depth], [seeds[i] for i in active]):
                finite(logits, len(active))
                for i, token in zip(active, logits.argmax(-1).tolist()):
                    generated[i].append(token)
        for row, ids, scores in zip(batch, generated, digit_logits):
            eos = ids[-1] == tokenizer.eos_token_id
            text = tokenizer.decode(ids[:-1] if eos else ids, skip_special_tokens=False,
                                    clean_up_tokenization_spaces=False)
            yield dict(**row, depth=depth, digit_logits=scores, top_id=ids[0],
                       generated_ids=ids, completion=text, stop_reason="eos" if eos else "length")


def measure(name, out):
    import torch
    import transformers

    if not Path("/kaggle/working").is_dir() or torch.cuda.device_count() != 1:
        raise RuntimeError("Each worker requires its own Kaggle T4.")
    if "T4" not in torch.cuda.get_device_name(0) or transformers.__version__ != "4.55.0":
        raise RuntimeError("Expected a Tesla T4 and transformers==4.55.0")
    start = time.monotonic()
    spec = mcleish.MODELS[name]
    data = (SOURCE / "prompts.jsonl").read_bytes()
    rows = [json.loads(line) for line in data.splitlines()]
    adapter = mcleish.load(name, "cuda:0")
    tokenizer = adapter.tokenizer
    if not tokenizer.is_fast or tokenizer.eos_token_id is None:
        raise ValueError("Expected a fast checkpoint tokenizer with EOS")
    backend = tokenizer.backend_tokenizer.to_str().encode()
    (out / f"{name}-tokenizer.json").write_bytes(backend)
    reference_ids = tokenizer.encode(REFERENCE_TEXT, add_special_tokens=False)
    validation = adapter.validate([reference_ids], 101)
    receipt = dict(status="validated", model=name, spec=spec, validation=validation,
                   validation_prompt_id="101-arithmetic-00", eos_token_id=tokenizer.eos_token_id,
                   corpus_sha256=sha256(data).hexdigest(), tokenizer_sha256=sha256(backend).hexdigest(),
                   environment=dict(python=platform.python_version(), torch=str(torch.__version__),
                                     transformers=transformers.__version__, cuda=torch.version.cuda,
                                     gpu=torch.cuda.get_device_name(0),
                                     cuda_visible_devices=os.environ["CUDA_VISIBLE_DEVICES"],
                                     dtype="float16", use_cache=False, add_special_tokens=False))
    path = out / f"{name}-checks.json"
    write_json(path, receipt)
    print(f"Validated {name}: {validation}", flush=True)

    groups = prepare(rows, tokenizer)
    pending = out / f"{name}.jsonl.partial"
    digest = sha256()
    count = 0
    with pending.open("wb") as stream, torch.inference_mode():
        for length, group in sorted(groups.items()):
            for start_index in range(0, len(group), 16):
                batch = group[start_index:start_index + 16]
                for record in generate(adapter, batch):
                    record.update(model=name, revision=spec["sha"])
                    line = (json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n").encode()
                    stream.write(line)
                    digest.update(line)
                    count += 1
                stream.flush()
                print(f"Generated {count} rows at prefix length {length}", flush=True)
    if count != len(rows) * len(DEPTHS):
        raise ValueError(f"Unexpected row count: {count}")
    pending.replace(out / f"{name}.jsonl")
    receipt.update(status="complete", rows=count, jsonl_sha256=digest.hexdigest(),
                   elapsed_seconds=time.monotonic() - start)
    write_json(path, receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["llama4", "regular"])
    parser.add_argument("raw", type=Path)
    args = parser.parse_args()
    try:
        measure(args.model, args.raw)
    except Exception:
        write_json(args.raw / f"{args.model}-failure.json", {"traceback": traceback.format_exc()})
        raise
