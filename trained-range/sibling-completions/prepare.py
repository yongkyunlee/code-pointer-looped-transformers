"""Freeze a W4 subset and eight plain-English questions without reading any scores."""
from collections import Counter
from hashlib import sha256
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

SEEDS = (101, 202, 303, 404)
TASKS = ("arithmetic", "lookup", "sorting", "indexing")
CORPUS_SHA = "fa74443d57433f5951b181526adf25b4c28009abe7443a7384c08ea700039725"
PLAIN = (
    ("The capital of France is", "Paris"),
    ("The day immediately after Monday is", "Tuesday"),
    ("Mira keeps a brass key in a jar. The key is in the", "jar"),
    ("The opposite of north is", "south"),
    ("A triangle has how many sides? Answer in words:", "three"),
    ("The first month of the calendar year is", "January"),
    ("Lena puts the green pen in a box and the red pen in a bag. The pen in the bag is", "red"),
    ("The largest planet in our solar system is", "Jupiter"),
)


def freeze(archive):
    with ZipFile(archive) as z:
        data = z.read("raw/corpus.jsonl")
    if sha256(data).hexdigest() != CORPUS_SHA:
        raise ValueError("Unexpected W4 corpus")
    original = [json.loads(line) for line in data.splitlines()]
    chosen = []
    for i, seed in enumerate(SEEDS):
        for j, category in enumerate(TASKS):
            cell = [row for row in original if row["seed"] == seed and row["category"] == category]
            rows = []
            for gold in range((i + j) % 2, 10, 2):
                candidates = [row for row in cell if row["gold"] == gold]
                assert len(candidates) == 2
                rows.append(min(candidates, key=lambda r: sha256(r["id"].encode()).digest()))
            # Select one row for the panel from one seed per category, independent of output.
            display_id = min(rows, key=lambda r: sha256(("display/" + r["id"]).encode()).digest())["id"]
            for row in rows:
                chosen.append(dict(row, source="w4", answers=[str(row["gold"])],
                                   display=i == j and row["id"] == display_id))
    for n, (prompt, answer) in enumerate(PLAIN):
        chosen.append(dict(id=f"plain-{n+1:02d}", seed=SEEDS[n//2], category="plain",
                           text=prompt, gold=answer, answers=[answer.lower()],
                           source="plain", display=n in (0, 6)))
    assert len({r["id"] for r in chosen}) == 88 and sum(r["display"] for r in chosen) == 6
    assert set(Counter(r["gold"] for r in chosen if r["source"] == "w4").values()) == {8}
    return b"".join((json.dumps(r, ensure_ascii=True, separators=(",", ":"))+"\n").encode() for r in chosen)


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--w4", type=Path, default=here.parent/"trained-depth-sweep"/"trained-depth-sweep-results.zip")
    parser.add_argument("--out", type=Path, default=here/"prompts.jsonl")
    args = parser.parse_args()
    args.out.write_bytes(freeze(args.w4))
