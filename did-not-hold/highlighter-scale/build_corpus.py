"""Rebuild the frozen corpus from two checksum-verified public-domain source archives."""
import argparse
import hashlib
import json
import random
import re
import zipfile
from pathlib import Path

GUTENBERG = "2d3c3ab548c653944310f37f536443ec85d0a0ad855fcae217a0c9efdce2d611"
SQLITE = "77823cb110929c2bcb0f5d48e4833b5c59a8a6e40cdea3936b99e199dbbe5784"
BOOKS = ("carroll-alice", "austen-emma", "melville-moby_dick")
SEEDS = (101, 202, 303, 404)
CATEGORIES = ("prose", "code", "arithmetic", "lookup")
KEYS = "ash bay elm fir oak pine birch lime maple palm larch cedar".split()


def archive(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Source digest mismatch: {path.name}")
    return zipfile.ZipFile(path)


def prose_pool(raw, book):
    paragraphs = re.split(r"\n\s*\n", raw.decode("latin-1").replace("\r\n", "\n"))
    passages = []
    for index, paragraph in enumerate(paragraphs):
        text = " ".join(paragraph.split())
        if (60 <= len(text) <= 160 and text.isascii() and 10 <= len(text.split()) <= 32
                and re.search(r"""[.!?]['")]*$""", text)):
            passages.append((text, f"{book} paragraph {index + 1}"))
    return passages


def code_pool(raw):
    code = raw.decode("utf-8")
    # Whole small functions with unindented closing brace and a single-line signature.
    functions = re.finditer(
        r"^(?:SQLITE_(?:API|PRIVATE)|static) [a-zA-Z_* ][a-zA-Z0-9_* ]*"
        r"\b([a-zA-Z_]\w*)\([^()\n]*\)\s*\{\n((?:[ \t]+[^\n]*\n){1,9})\}", code, re.M
    )
    pool = []
    seen_names = set()
    for match in functions:
        text = match[0]
        if (65 <= len(text) <= 160 and text.isascii() and "/" not in text
                and match[1] not in seen_names):
            pool.append((text, f"SQLite 3.46.1 sqlite3.c {match[1]}"))
            seen_names.add(match[1])
    return pool


def arithmetic(rng, ordinal):
    op = ordinal % 3
    if op == 0:
        a, b = rng.randint(11, 98), rng.randint(11, 98)
        value = (a + b) % 10
        expression = f"{a} + {b}"
    elif op == 1:
        a, b = rng.randint(11, 98), rng.randint(2, 9)
        value = (a * b) % 10
        expression = f"{a} * {b}"
    else:
        a, b, c = rng.randint(11, 98), rng.randint(2, 9), rng.randint(11, 98)
        value = (a * b + c) % 10
        expression = f"{a} * {b} + {c}"
    return f"Last digit of 17 + 28 =5. Last digit of {expression} ={value}", str(value)


def lookup(rng, ordinal):
    keys = rng.sample(KEYS, 5)
    values = rng.sample(range(10), 4)
    pairs = list(zip(keys[:4], map(str, values)))
    query_position = rng.randrange(4)
    query = keys[query_position]
    if ordinal % 2:
        pairs.append((keys[4], query))
        query = keys[4]
    rng.shuffle(pairs)
    entries = ", ".join(f"{key}={v}" for key, v in pairs)
    value = str(values[query_position])
    return f"{entries}. Follow names to a digit. Value of {query}={value}", value


def build(gutenberg_path, sqlite_path):
    with archive(gutenberg_path, GUTENBERG) as source:
        books = {b: prose_pool(source.read(f"gutenberg/{b}.txt"), b) for b in BOOKS}
    with archive(sqlite_path, SQLITE) as source:
        functions = code_pool(source.read("sqlite-amalgamation-3460100/sqlite3.c"))

    used = set()
    rows = []
    for seed in SEEDS:
        for split, size in (("calibration", 3), ("test", 12)):
            for category in CATEGORIES:
                rng = random.Random(f"highlighter-scale-v1/{seed}/{split}/{category}")
                for ordinal in range(size):
                    answer = None
                    if category in ("prose", "code"):
                        pool = books[BOOKS[ordinal % len(BOOKS)]] if category == "prose" else functions
                        text, source = rng.choice([pair for pair in pool if pair[0] not in used])
                    else:
                        generator = arithmetic if category == "arithmetic" else lookup
                        source = "Original deterministic task"
                        while True:
                            text, answer = generator(rng, ordinal)
                            if text not in used:
                                break
                    assert text not in used
                    used.add(text)
                    rows.append(dict(id=f"{split}-{seed}-{category}-{ordinal:02}", seed=seed,
                                     split=split, category=category, text=text, answer=answer,
                                     source=source))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gutenberg", type=Path, help="NLTK gutenberg.zip")
    parser.add_argument("sqlite", type=Path, help="sqlite-amalgamation-3460100.zip")
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("corpus.jsonl"))
    args = parser.parse_args()
    rows = build(args.gutenberg, args.sqlite)
    args.out.write_text("".join(json.dumps(row, ensure_ascii=True) + "\n" for row in rows))
