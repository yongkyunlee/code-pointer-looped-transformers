"""Variable chains with single-digit values. Deterministic from a named seed.

Item: a=4, b=a+3, c=b-2, ...; k steps after the start value. Every value stays in 0..9, so each value is
one token in the Ouro and Llama tokenizers.
"""
import random

LETTERS = "abcdefghij"


def chain(rng, k):
    v = [rng.randint(0, 9)]
    ops = []
    for _ in range(k):
        while True:
            sign = rng.choice("+-")
            d = rng.randint(1, 9)
            nv = v[-1] + d if sign == "+" else v[-1] - d
            if 0 <= nv <= 9:
                break
        ops.append((sign, d))
        v.append(nv)
    return v, ops


def problem(v, ops):
    parts = [f"a={v[0]}"] + [f"{LETTERS[i + 1]}={LETTERS[i]}{s}{d}" for i, (s, d) in enumerate(ops)]
    return "Problem: " + ", ".join(parts) + "."


def work(v, upto=None):
    upto = len(v) - 1 if upto is None else upto
    return ", ".join(f"{LETTERS[i]}={v[i]}" for i in range(1, upto + 1))


FEWSHOT_SEED = "loops-vs-cot/fewshot"


def fewshot(mode):
    rng = random.Random(FEWSHOT_SEED)
    out = []
    for k in (2, 3, 4):
        v, ops = chain(rng, k)
        last = LETTERS[k]
        if mode == "direct":
            out.append(f"{problem(v, ops)} Answer: {last}={v[-1]}")
        else:
            out.append(f"{problem(v, ops)} Work: {work(v)}. Answer: {last}={v[-1]}")
    return "\n\n".join(out) + "\n\n"


def items(seed, ks, per_k):
    rng = random.Random(seed)
    rows = []
    for k in ks:
        for j in range(per_k):
            v, ops = chain(rng, k)
            rows.append({"id": f"{seed}/k{k}/{j}", "k": k, "values": v, "ops": ops})
    return rows


def direct_prompt(it):
    k = it["k"]
    return fewshot("direct") + f"{problem(it['values'], it['ops'])} Answer: {LETTERS[k]}="


def written_prompt(it):
    return fewshot("written") + f"{problem(it['values'], it['ops'])} Work:"


def corrupted(it, rng):
    """T2: written work for steps 1..k-1 with one wrong value at step m, carried forward consistently.
    The prompt ends at the last variable's '=' so the next token is the model's value for step k."""
    v, ops, k = it["values"], it["ops"], it["k"]
    for _ in range(100):
        m = rng.randint(1, k - 1)
        delta = rng.choice([-3, -2, -1, 1, 2, 3])
        w = list(v[:m]) + [v[m] + delta]
        ok = 0 <= w[m] <= 9
        for i in range(m, k):
            s, d = ops[i]
            nxt = w[i] + d if s == "+" else w[i] - d
            if i < k - 1:
                ok = ok and 0 <= nxt <= 9
            w.append(nxt)
        if ok and 0 <= w[k] <= 9 and w[k] != v[k]:
            return m, delta, w
    return None


def t2_prompt(it, w):
    k = it["k"]
    return (fewshot("written") + f"{problem(it['values'], it['ops'])} Work: "
            + ", ".join(f"{LETTERS[i]}={w[i]}" for i in range(1, k)) + f", {LETTERS[k]}=")
