"""Materialize the authors' validation stream and the shared M9 prompt file."""

import gzip
import json
import random

import numpy as np
import sentencepiece as spm

from spec import BLOCKS, C4_SHA, SEED, TOKEN_SHA, WINDOW, verified


def generate(shard, tokenizer, out):
    verified(shard, C4_SHA)
    tok = spm.SentencePieceProcessor(model_file=str(verified(tokenizer, TOKEN_SHA)))
    stream, prompts, fit, check = [], [], [], []
    n = BLOCKS * WINDOW + 1
    with gzip.open(shard, "rt", encoding="utf-8") as f:
        for line_id, line in enumerate(f):
            text = json.loads(line)["text"]
            if not text:
                continue
            if len(stream) < n:
                if line_id >= 3000:
                    raise ValueError("Gate overlaps R1 docs")
                stream.extend(tok.encode(text + "<STORY_SEP>"))
            if line_id < 3000:
                continue
            if line_id < 6000:
                rows, count = prompts, 100
            elif line_id < 8000:
                rows, count = fit, 128
            else:
                rows, count = check, 16
            if len(rows) == count:
                continue
            ids = tok.encode(text)[:41]
            if len(ids) < 41 or tok.unk_id() in ids:
                continue
            prefix = tok.decode(ids[:40])
            if tok.encode(prefix) != ids[:40] or len(prefix.split()) < 8:
                continue
            rows.append(dict(doc=line_id, text=prefix, ids=ids))
            if len(check) == 16:
                break
    assert len(stream) >= n and [len(x) for x in (prompts, fit, check)] == [100, 128, 16]
    np.save(out / "validation.npy", np.asarray(stream[:n], dtype="<u2"))
    for filename, rows in (("prompts", prompts), ("fit", fit), ("lens-check", check)):
        (out / (filename + ".jsonl")).write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        )


def task_rows(tok, prompts):
    rng = random.Random(SEED)
    rows = {}

    def add(name, prefix, suffix):
        ids = tok.encode(prefix)
        joined = tok.encode(prefix + " " + suffix)
        if not ids or joined[: len(ids)] != ids or len(joined) <= len(ids):
            raise ValueError(f"Ambiguous answer boundary on {name}")
        rows.setdefault(name, []).append((joined, len(ids)))

    letters = list("ABCDEFGH")
    for _ in range(64):
        a, b, c = rng.sample(range(10), 3)
        digits = f"{a} {b} {c}"
        add("copy", f"List: 7 2 9. Copy: 7 2 9. List: {digits}. Copy:", digits)
        keys = rng.sample(letters, 3)
        vals = rng.sample(range(10), 3)
        pick = rng.randrange(3)
        table = ", ".join(f"{k}={v}" for k, v in zip(keys, vals))
        add("lookup", f"X=5, Y=1. X? 5. {table}. {keys[pick]}?", str(vals[pick]))
        mids = rng.sample(list("JKLMNPQR"), 3)
        edges = [f"{k}->{m}" for k, m in zip(keys, mids)] + [
            f"{m}->{v}" for m, v in zip(mids, vals)
        ]
        rng.shuffle(edges)
        add(
            "two-hop",
            "X->Y, Y->5. X in 2 steps? 5. " + ", ".join(edges) + f". {keys[pick]} in 2 steps?",
            str(vals[pick]),
        )
        units = rng.randint(1, 9)
        left = 10 * rng.randint(1, 7) + units
        right = rng.randint(10 - units, 9)
        add("carry", f"26 + 8 = 34. {left} + {right} =", str(left + right))
    rows["text"] = [(row["ids"], 1) for row in prompts[:64]]
    return rows


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]
