"""Read the exact W4 and 00zv prompt bytes without reading either study's scores."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent
W4_ARCHIVE_COMMIT = "d00553220f33171d7d20a2ec3ce0098e52b9f089"
W4_CORPUS_SHA = "fa74443d57433f5951b181526adf25b4c28009abe7443a7384c08ea700039725"
ZV_PROMPTS_COMMIT = "3adb202fdabaebad0cc56296681b0e11a42589b3"
ZV_PROMPTS_SHA = "c03da78669f8f3e0762ce0871470310ef163bc338839a72fa9609dc700a3f991"


def freeze(loop_root):
    with ZipFile(loop_root / "trained-depth-sweep" / "trained-depth-sweep-results.zip") as archive:
        corpus_bytes = archive.read("raw/corpus.jsonl")
    prompt_bytes = (loop_root / "sibling-completions" / "prompts.jsonl").read_bytes()
    for data, expected in ((corpus_bytes, W4_CORPUS_SHA), (prompt_bytes, ZV_PROMPTS_SHA)):
        if sha256(data).hexdigest() != expected:
            raise ValueError("Prompt source differs from the registered SHA-256")

    corpus = [json.loads(line) for line in corpus_bytes.splitlines()]
    prompts = [json.loads(line) for line in prompt_bytes.splitlines()]
    by_id = {row["id"]: row for row in corpus}
    if len(by_id) != 320 or len(corpus) != 320 or len({row["id"] for row in prompts}) != 88:
        raise ValueError("Unexpected number of frozen prompt IDs")
    if Counter(row["source"] for row in prompts) != {"w4": 80, "plain": 8}:
        raise ValueError("Unexpected completion sample")
    for row in prompts:
        if row["source"] == "w4":
            original = by_id[row["id"]]
            if original != {k: row[k] for k in original}:
                raise ValueError(f"Completion sample differs from W4 on {row['id']}")
    return {"corpus.jsonl": corpus_bytes, "prompts.jsonl": prompt_bytes}


if __name__ == "__main__":
    for name, content in freeze(HERE.parent).items():
        print(name, len(content.splitlines()), sha256(content).hexdigest())
