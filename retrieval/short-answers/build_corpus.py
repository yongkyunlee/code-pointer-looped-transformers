"""Rebuild and independently solve the frozen Highlighter Answers corpus."""
import argparse
import hashlib
import json
import random
import re
from pathlib import Path

SEEDS = (101, 202, 303, 404)
CATEGORIES = ("arithmetic", "lookup", "counting", "ordering")
COLORS = ("red", "blue", "green", "yellow", "gray", "white")
OLD_SHA = "3141743c62180152b9604c5691732a6496abed57ff8df766b5e964e7b7e1ce98"
HERE = Path(__file__).resolve().parent


def solve(category, prompt):
    """Parse just the question as displayed, independently of its generator's gold."""
    if category == "arithmetic":
        expression = prompt.rsplit("Last digit of ", 1)[1].removesuffix(" =")
        terms = expression.split(" + ")
        total = 0
        for term in terms:
            product = 1
            for factor in term.split(" * "):
                product *= int(factor)
            total += product
        return str(total % 10)
    if category == "lookup":
        entries, query = prompt.removesuffix("=").split(". Follow names to a digit. Value of ")
        values = dict(entry.split("=") for entry in entries.split(", "))
        visited = set()
        while not query.isdecimal():
            if query in visited:
                raise ValueError("Cyclic lookup")
            visited.add(query)
            query = values[query]
        return query
    if category == "counting":
        words, target = re.fullmatch(r"Colors: ([a-z ]+)\. Number of ([a-z]+) entries =", prompt).groups()
        words = words.split()
        assert len(words) == 8 and set(words) <= set(COLORS) and target in COLORS
        return str(words.count(target))
    if category == "ordering":
        digits, position = re.fullmatch(
            r"Digits: ([0-9 ]+)\. Sort from smallest to largest\. Digit at position ([1-5]) \(first is 1\) =",
            prompt,
        ).groups()
        digits = [int(x) for x in digits.split()]
        assert len(set(digits)) == len(digits) == 5
        matches = [x for x in digits if sum(y < x for y in digits) == int(position) - 1]
        assert len(matches) == 1
        return str(matches[0])
    raise ValueError(category)


def wave1_items(path):
    contents = path.read_bytes()
    if hashlib.sha256(contents).hexdigest() != OLD_SHA:
        raise ValueError("Wave 1 corpus checksum mismatch")
    rows = {}
    for line in contents.splitlines():
        old = json.loads(line)
        category = old["category"]
        if old["split"] != "test" or category not in ("arithmetic", "lookup"):
            continue
        answer = old["answer"]
        assert old["text"].endswith("=" + answer)
        rows[old["id"]] = (old["text"][:-len(answer)], answer)
    assert len(rows) == 96
    return rows


def build(path):
    old = wave1_items(path)
    used = set()
    rows = []
    for seed in SEEDS:
        for category in CATEGORIES:
            rng = random.Random(f"highlighter-answers-v1/{seed}/{category}")
            # Per panel, every count from 0 to 5 appears twice. Every rank appears
            # at least twice; rotate the two extra ranks across the four panels.
            counts = list(range(6)) * 2
            ranks = [(i + SEEDS.index(seed)) % 5 + 1 for i in range(12)]
            rng.shuffle(counts)
            rng.shuffle(ranks)
            for ordinal in range(12):
                item_id = f"test-{seed}-{category}-{ordinal:02}"
                if category == "counting":
                    count = counts[ordinal]
                    target = rng.choice(COLORS)
                    other = [c for c in COLORS if c != target]
                    words = [target] * count + rng.choices(other, k=8-count)
                    rng.shuffle(words)
                    prompt = f"Colors: {' '.join(words)}. Number of {target} entries ="
                    answer = str(count)
                elif category == "ordering":
                    digits = rng.sample(range(10), 5)
                    rank = ranks[ordinal]
                    listing = " ".join(map(str, digits))
                    prompt = f"Digits: {listing}. Sort from smallest to largest. Digit at position {rank} (first is 1) ="
                    answer = str(sorted(digits)[rank - 1])
                else:
                    prompt, answer = old[item_id]
                assert prompt.endswith("=") and prompt not in used
                assert re.fullmatch(r"[0-9]", answer) and solve(category, prompt) == answer, item_id
                used.add(prompt)
                rows.append(dict(id=item_id, seed=seed, category=category, prompt=prompt, answer=answer))
    assert len(rows) == len(used) == 192 and len({r["id"] for r in rows}) == 192
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=HERE.parent / "highlighter-scale/corpus.jsonl")
    parser.add_argument("--out", type=Path, default=HERE / "corpus.jsonl")
    parser.add_argument("--check", action="store_true", help="Verify existing output byte for byte")
    args = parser.parse_args()
    output = "".join(json.dumps(row) + "\n" for row in build(args.source)).encode("utf-8")
    if args.check:
        if args.out.read_bytes() != output:
            raise ValueError("Existing corpus differs from deterministic build")
    else:
        args.out.write_bytes(output)
    print(hashlib.sha256(output).hexdigest(), args.out)
