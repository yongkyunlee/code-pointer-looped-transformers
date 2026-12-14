"""Freeze pointer graphs and verify exact tokenizer boundaries before any model run."""
import hashlib
import json
import random
import string
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"
MODELS = ("llama4", "regular", "llama32")
SEEDS = (61011, 61012, 61013)
DEPTHS = (1, 2, 4, 8, 16, 32)
SPECS = json.loads((ROOT.parent / "mac-setup/models.json").read_text()) if not (ROOT / "models.json").exists() else json.loads((ROOT / "models.json").read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def load_rows(split):
    return [json.loads(line) for line in (RAW / f"{split}.jsonl").read_text().splitlines()]


def batches(train, seed):
    rng = random.Random(seed)
    groups = [[r for r in train if r["hops"] == h] for h in range(1, 5)]
    for group in groups:
        rng.shuffle(group)
    for i in range(0, 256, 2):
        batch = [row for group in groups for row in group[i:i + 2]]
        rng.shuffle(batch)
        yield batch


def prepare():
    RAW.mkdir(exist_ok=True)
    dump(ROOT / "models.json", {m: SPECS[m] for m in MODELS})
    toks, hashes = [], {}
    for name in MODELS:
        spec = SPECS[name]
        path = Path.home() / ".cache/huggingface/hub" / ("models--" + spec["repo"].replace("/", "--")) / "snapshots" / spec["revision"] / "tokenizer.json"
        toks.append(Tokenizer.from_file(str(path)))
        hashes[name] = sha(path)
    seen = set()
    for split, seed, counts in [("pilot", 61003, [2]*4), ("train", 61001, [256]*4),
                                ("test", 61002, [64,64,64,64,64,128,64,64])]:
        rng = random.Random(seed)
        alphabet = string.ascii_lowercase[13:] if split == "test" else string.ascii_lowercase[:13]
        pool = list(alphabet + alphabet.upper())
        with (RAW / f"{split}.jsonl").open("w") as out:
            for hops, count in enumerate(counts, 1):
                for index in range(count):
                    cycle = rng.sample(pool, 12)
                    start = rng.randrange(12)
                    edges = list(zip(cycle, cycle[1:] + cycle[:1]))
                    rng.shuffle(edges)
                    text = "Table: " + ", ".join(f"{a} -> {b}" for a,b in edges)
                    text += f". Start at {cycle[start]}, take {hops} step{'s' if hops != 1 else ''}. Answer:"
                    answer = cycle[(start + hops) % 12]
                    assert tuple(sorted(edges)) not in seen
                    seen.add(tuple(sorted(edges)))
                    encodings = []
                    for tok in toks:
                        ids = tok.encode(text, add_special_tokens=False).ids
                        joint = tok.encode(text + " " + answer, add_special_tokens=False).ids
                        assert joint[:-1] == ids and tok.decode(joint[-1:]) == " " + answer
                        bos = tok.token_to_id("<|begin_of_text|>")
                        assert bos is not None
                        encodings.append(([bos, *ids], joint[-1]))
                    assert encodings.count(encodings[0]) == len(toks)
                    ids, gold = encodings[0]
                    row_id = f"{split}-{hops}-{index:03}"
                    state_seed = int.from_bytes(hashlib.sha256(("M6:" + row_id).encode()).digest()[:4], "big")
                    row = dict(id=row_id, text=text, answer=answer, gold=gold, ids=ids, state_seed=state_seed, hops=hops)
                    out.write(json.dumps(row, separators=(",", ":")) + "\n")
    manifest = {s:sha(RAW / f"{s}.jsonl") for s in ("pilot","train","test")}
    lengths = {s:sorted({len(r["ids"]) for r in load_rows(s)}) for s in manifest}
    dump(RAW / "data.json", dict(prompt_sha256=manifest, tokenizer_sha256=hashes, lengths=lengths))
    print(lengths, flush=True)


if __name__ == "__main__":
    prepare()
