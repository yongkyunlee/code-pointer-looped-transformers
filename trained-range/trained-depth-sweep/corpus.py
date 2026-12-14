"""Generate the same 320 digit clozes for every checkpoint, without model dependencies."""
import json
import random
from collections import Counter

# Seed-stratified streams, key vocabulary and cloze format follow highlighter-scale.
SEEDS = (101, 202, 303, 404)
CATEGORIES = ("arithmetic", "lookup", "sorting", "indexing")
KEYS = "ash bay elm fir oak pine birch lime maple palm larch cedar".split()
ORDINALS = ("first", "second", "third", "fourth", "fifth")
DIGITS = tuple(range(10))


def example(rng, category, index):
    """Generate inputs, then calculate their answer independently of the target quota."""
    if category == "arithmetic":
        a, b = rng.randint(10, 79), rng.randint(10, 79)
        op = "+" if index % 2 == 0 else "-"
        if op == "-":
            a, b = max(a, b), min(a, b)
        answer = (a + b if op == "+" else a - b) % 10
        return f"Last digit of 17 + 28 =5. Last digit of {a} {op} {b} =", answer

    values = rng.sample(DIGITS, 5)
    position = rng.randrange(len(values))
    if category == "lookup":
        names = rng.sample(KEYS, 5)
        pairs = ", ".join(f"{key}={value}" for key, value in zip(names, values))
        return f"{pairs}. Value of {names[position]}=", values[position]

    sequence = ", ".join(map(str, values))
    if category == "sorting":
        return (f"Digits: {sequence}. Sort smallest to largest. "
                f"The {ORDINALS[position]} digit after sorting="), sorted(values)[position]
    if category == "indexing":
        return f"List: {sequence}. The {ORDINALS[position]} digit in this list=", values[position]
    raise ValueError(category)


def build():
    seen = set()
    rows = []
    for seed in SEEDS:
        for category in CATEGORIES:
            rng = random.Random(f"trained-depth-v1/{seed}/{category}")
            gold_order = list(DIGITS) * 2
            rng.shuffle(gold_order)
            for index, target in enumerate(gold_order):
                while True:
                    text, answer = example(rng, category, index)
                    if answer == target and text not in seen:
                        break
                seen.add(text)
                rows.append(dict(id=f"{seed}-{category}-{index:02}", seed=seed,
                                 category=category, text=text, gold=answer))
    expected = {(s, c, d): 2 for s in SEEDS for c in CATEGORIES for d in DIGITS}
    counts = Counter((r["seed"], r["category"], r["gold"]) for r in rows)
    if counts != expected or len(rows) != len(seen):
        raise ValueError("Corpus is duplicated or imbalanced")
    return rows


def jsonl_bytes():
    return "".join(json.dumps(row, ensure_ascii=True) + "\n" for row in build()).encode()


if __name__ == "__main__":
    import sys
    sys.stdout.buffer.write(jsonl_bytes())
