"""Construct the frozen, answer-balanced prompts using only Python's standard library."""
import json
import random
from pathlib import Path

SEEDS = (113, 227, 349, 461)
WORDS = "ash birch cedar elm fir holly larch maple oak pine plum spruce willow yew".split()


def addition(rng, digit):
    left = rng.randint(10, 99)
    right = 10 * rng.randint(1, 9) + (digit - left) % 10
    return f"What is the last digit of {left} + {right}?\nAnswer:"


def lookup(rng, digit):
    keys = rng.sample(WORDS, 5)
    values = [digit] + rng.sample([n for n in range(10) if n != digit], 4)
    pairs = [f"{key}={value}" for key, value in zip(keys, values)]
    rng.shuffle(pairs)
    return f"{', '.join(pairs)}. What digit is assigned to {keys[0]}?\nAnswer:"


def build():
    rows = []
    used = set()
    for seed in SEEDS:
        for task, make in (("addition", addition), ("lookup", lookup)):
            for split, size in (("calibration", 10), ("test", 30)):
                rng = random.Random(f"stopping-rule-v1/{seed}/{task}/{split}")
                digits = list(range(10)) * (size // 10)
                rng.shuffle(digits)
                for index, digit in enumerate(digits):
                    while True:
                        prompt = make(rng, digit)
                        if prompt not in used:
                            break
                    used.add(prompt)
                    rows.append(dict(id=f"{split}-{seed}-{task}-{index:02d}", seed=seed,
                                     task=task, split=split, prompt=prompt, answer=str(digit)))
    return rows


if __name__ == "__main__":
    Path(__file__).with_name("corpus.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in build()))
