"""Paired binary additions with an exact, controlled carry distance."""

import hashlib
import json
import random

import numpy as np


def sum_bits(tokens):
    """Decode both operands, add them as Python integers and include overflow."""
    a = sum((int(t) >> 1) << i for i, t in enumerate(tokens))
    b = sum((int(t) & 1) << i for i, t in enumerate(tokens))
    total = a + b
    return [(total >> i) & 1 for i in range(len(tokens))]


def _held_out(tokens):
    # 00 and 11 have the same key, so the two counterfactuals stay together.
    # Equal inputs generated at a different source or seed always stay on the
    # same side of this partition, even on the small eight-digit task.
    key = bytes(0 if t in (0, 3) else t for t in tokens)
    return hashlib.blake2b(key, digest_size=1, person=b'carry-split').digest()[0] < 64


def _pair(rng, size, distance, held_out):
    for _ in range(10000):
        source = rng.randrange(size - distance + 1)
        end = source + distance
        tokens = [rng.randrange(4) for _ in range(size)] + [0]
        tokens[source] = 0
        for i in range(source + 1, end):
            tokens[i] = rng.choice((1, 2))
        if end < size:
            # Reset the carry above the witness, regardless of its incoming bit.
            tokens[end] = rng.choice((0, 3))
        if _held_out(tokens) == held_out:
            generated = tokens.copy()
            generated[source] = 3
            return (tokens, generated) if rng.randrange(2) else (generated, tokens)
    raise RuntimeError('Failed to generate a carry pair in the requested partition')


def generate(seed, split, start, count, size, chain):
    """Return [count, size+1] token IDs and exact-sum bits, least significant first.

    Each token encodes the operand bits as 2*a+b. The final token is always
    00 and stores the overflow in the target. Adjacent input rows differ only
    at their common source, 00 vs 11. The furthest changed sum bit is exactly
    `chain` positions above it. With chain=0 the distance is uniform from
    one to six for each pair. ``train`` uses a separate input partition from
    every evaluation split. Split and seed also determine the sampling stream.
    """
    if size < 8 or not 0 <= chain <= size:
        raise ValueError('Expected size >= 8 and chain between zero and size')
    if start < 0 or count < 0 or start % 2 or count % 2:
        raise ValueError('Paired data require nonnegative, even start and count')
    inputs = np.empty((count, size + 1), dtype=np.int64)
    labels = np.empty_like(inputs, dtype=np.bool_)
    for row in range(0, count, 2):
        key = json.dumps([seed, split, (start + row) // 2, size, chain], separators=(',', ':'))
        digest = hashlib.blake2b(key.encode(), digest_size=16, person=b'carry-pair-v1').digest()
        rng = random.Random(int.from_bytes(digest, 'little'))
        distance = chain or rng.randint(1, 6)
        for variant, tokens in enumerate(_pair(rng, size, distance, split != 'train')):
            inputs[row + variant] = tokens
            labels[row + variant] = sum_bits(tokens)
    return inputs, labels
