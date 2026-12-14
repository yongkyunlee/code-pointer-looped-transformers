"""ListOps-style generators, exact tree labels and disjoint observation sets."""
import hashlib
import random
from functools import lru_cache

OPS = ("[MIN", "[MAX", "[SM")
VOCAB = list(map(str, range(10))) + list(OPS) + ["]", "<pad>"]
TOKEN = {word: i for i, word in enumerate(VOCAB)}
PAD = TOKEN["<pad>"]
DISPLAY = "[MIN 8 [MAX 3 [MIN 7 [SM 4 5] 2] [SM [MAX 1 9] 6]]]"
DISPLAY = DISPLAY.replace("]", " ]")
SEEDS = (1729, 1730, 1731, 1732)


def tree(rng, depth):
    if not depth:
        return rng.randrange(10)
    op = rng.choice(OPS)
    n = rng.choice((2, 3))
    spine = rng.randrange(n)
    children = []
    for j in range(n):
        subdepth = depth - 1 if j == spine else int(depth > 1 and rng.random() < .25)
        children.append(tree(rng, subdepth))
    return op, tuple(children)


def parse(text):
    words = iter(text.split())
    def take(word):
        if word not in OPS:
            return int(word)
        children = []
        for child in words:
            if child == "]":
                return word, tuple(children)
            children.append(take(child))
        raise ValueError("Unclosed expression")
    root = take(next(words))
    assert next(words, None) is None
    return root


def encode(root):
    words, nodes = [], []
    def visit(node):
        if isinstance(node, int):
            words.append(str(node))
            return node, 0
        op, children = node
        words.append(op)
        pairs = [visit(child) for child in children]
        values, heights = zip(*pairs)
        value = {OPS[0]: min, OPS[1]: max, OPS[2]: lambda x: sum(x) % 10}[op](values)
        height = 1 + max(heights)
        nodes.append((len(words), value, height))
        words.append("]")
        return value, height
    visit(root)
    return " ".join(words), nodes


def draw(rng, depth):
    while True:
        root = tree(rng, depth)
        text, nodes = encode(root)
        if len(text.split()) <= 96:
            return text, nodes


def bucket(text):
    return hashlib.sha256(text.encode()).digest()[0] % 10


def examples(rng, depth, n, buckets, seen=None):
    result = []
    while len(result) < n:
        text, _ = draw(rng, depth)
        if text == DISPLAY or bucket(text) not in buckets or (seen is not None and text in seen):
            continue
        if seen is not None:
            seen.add(text)
        result.append(text)
    return result


@lru_cache(maxsize=8192)
def record(text):
    rebuilt, nodes = encode(parse(text))
    assert rebuilt == text
    return [TOKEN[word] for word in text.split()], nodes


def relabel(template, rng, seen):
    words = template.split()
    rows = []
    while len(rows) < 48:
        text = " ".join(str(rng.randrange(10)) if w.isdigit() else w for w in words)
        if text != DISPLAY and text not in seen and bucket(text) == 9:
            rows.append(text)
            seen.add(text)
    return rows


def datasets():
    data = {}
    for split, seed, n, b in (("test", 31001, 192, 7), ("probe_fit", 31002, 128, 8)):
        rng = random.Random(seed)
        seen = set()
        data[split] = [expr for depth in range(1, 11)
                       for expr in examples(rng, depth, n, {b}, seen)]
    structure, digits = random.Random(31003), random.Random(31004)
    templates, shapes, seen = [], set(), set()
    for depth in range(5, 9):
        while sum(t["depth"] == depth for t in templates) < 12:
            text, _ = draw(structure, depth)
            shape = tuple("d" if w.isdigit() else w for w in text.split())
            if shape in shapes:
                continue
            shapes.add(shape)
            templates.append(dict(depth=depth, template=text, expressions=relabel(text, digits, seen)))
    data["templates"] = templates
    data["display"] = dict(template=DISPLAY, expressions=relabel(DISPLAY, random.Random(31005), seen))
    return data


def schedule(rng, values):
    while True:
        block = list(values)
        rng.shuffle(block)
        yield from block

