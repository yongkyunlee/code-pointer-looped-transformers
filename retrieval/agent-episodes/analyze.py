"""Analyze A1 rows from the Kaggle run against the preregistered measures.

Usage: python analyze.py RAW_DIR   (RAW_DIR holds <model>.jsonl; writes results/summary.json)
Rows: unzip results/agent-episodes-raw.zip and pass agent-episodes-raw. The archive is the full Kaggle run, which also
held three experiments the post does not use. load() keeps only the A1 rows.
Intervals: 95% paired bootstrap over items, 10,000 resamples, seed 0.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
B = 10000
RNG = np.random.default_rng(0)
OURO = ("ouro14", "ouro26")


def boot(vals):
    v = np.asarray(vals, dtype=float)
    if len(v) == 0:
        return None
    idx = RNG.integers(0, len(v), (B, len(v)))
    m = v[idx].mean(1)
    return dict(mean=round(float(v.mean()), 4), lo=round(float(np.percentile(m, 2.5)), 4),
                hi=round(float(np.percentile(m, 97.5)), 4), n=len(v))


def boot_ratio(a, b):
    """Ratio of means sum(a)/sum(b) over paired units."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) == 0 or b.sum() == 0:
        return None
    idx = RNG.integers(0, len(a), (B, len(a)))
    den = b[idx].sum(1)
    r = np.where(den > 0, a[idx].sum(1) / np.maximum(den, 1e-9), np.nan)
    return dict(ratio=round(float(a.sum() / b.sum()), 4), lo=round(float(np.nanpercentile(r, 2.5)), 4),
                hi=round(float(np.nanpercentile(r, 97.5)), 4), n=len(a))


def load(raw):
    rows = defaultdict(list)
    meta = {}
    for f in sorted(Path(raw).glob("*.jsonl")):
        for line in f.open():
            r = json.loads(line)
            if r.get("kind") in ("point", "episode"):
                if r["exp"] == "a1":
                    rows[(r["exp"], r["kind"])].append(r)
            elif r.get("exp", "a1") == "a1":
                meta.setdefault(f.stem, []).append({k: v for k, v in r.items() if k not in ("steps",)})
    ran = {r["model"] for rs in rows.values() for r in rs}
    return rows, {m: v for m, v in meta.items() if m in ran}


def pct(x):
    return None if x is None else round(100 * x, 1)


# ------------------------------------------------------------------ A1
def a1(rows):
    pts, eps = rows[("a1", "point")], rows[("a1", "episode")]
    acc = defaultdict(list)
    by = {}
    for r in pts:
        acc[(r["model"], r["d"], r["point"], r["depth"])].append(r["correct"])
        by[(r["model"], r["d"], r["point"], r["depth"], r["item"])] = r
    table = {f"{m} d={d} {p} @{dep}": pct(np.mean(v)) for (m, d, p, dep), v in sorted(acc.items())}
    epsucc = defaultdict(list)
    epby = {}
    for r in eps:
        epsucc[(r["model"], r["d"], r["depth"])].append(r["summary"]["success"])
        epby[(r["model"], r["d"], r["depth"], r["item"])] = r
    ep_table = {f"{m} d={d} @{dep}": pct(np.mean(v)) for (m, d, dep), v in sorted(epsucc.items())}
    tests = {}
    for m in OURO:
        items = sorted({k[4] for k in by if k[0] == m})

        def val(d, p, dep, it):
            r = by.get((m, d, p, dep, it))
            return None if r is None else float(r["correct"])

        # A1a: gain at D1 minus gain at D0, d=4, 4 vs 2 loops
        diffs, g1, g0 = [], [], []
        for it in items:
            v = [val(4, "D1", 4, it), val(4, "D1", 2, it), val(4, "D0", 4, it), val(4, "D0", 2, it)]
            if None not in v:
                diffs.append((v[0] - v[1]) - (v[2] - v[3]))
                g1.append(v[0] - v[1])
                g0.append(v[2] - v[3])
        tests[f"A1a {m}"] = dict(gain_D1=boot(g1), gain_D0=boot(g0), difference=boot(diffs))
        # A1c: D2 share choosing answer; D1 share skipping to answer
        for p in ("D2", "D1"):
            for d in (0, 4):
                share = {}
                for dep in (1, 2, 3, 4):
                    xs = [by[(m, d, p, dep, it)]["call"][0] == "answer" for it in items if (m, d, p, dep, it) in by]
                    if xs:
                        share[dep] = pct(np.mean(xs))
                tests[f"A1c {m} {p} d={d} answer share"] = share
        # A1d: CF follows the record vs memory
        for d in (0, 4):
            out = {}
            for dep in (1, 2, 3, 4):
                rs = [by[(m, d, "CF", dep, it)] for it in items if (m, d, "CF", dep, it) in by]
                if rs:
                    out[dep] = dict(record=pct(np.mean([r["correct"] for r in rs])),
                                    memory=pct(np.mean([bool(r["memory"]) for r in rs])))
            tests[f"A1d {m} CF d={d}"] = out
        # A1e: episode success ratio vs product of point ratios (4/2)
        for d in (0, 4):
            e4 = [float(epby[(m, d, 4, it)]["summary"]["success"]) for it in items if (m, d, 4, it) in epby
                  and (m, d, 2, it) in epby]
            e2 = [float(epby[(m, d, 2, it)]["summary"]["success"]) for it in items if (m, d, 4, it) in epby
                  and (m, d, 2, it) in epby]
            prod = 1.0
            parts = {}
            for p in ("D0", "D1", "D3"):
                a4 = np.mean([val(d, p, 4, it) for it in items if val(d, p, 4, it) is not None])
                a2 = np.mean([val(d, p, 2, it) for it in items if val(d, p, 2, it) is not None])
                parts[p] = round(float(a4 / a2), 3) if a2 > 0 else None
                prod *= (a4 / a2) if a2 > 0 else np.nan
            tests[f"A1e {m} d={d}"] = dict(episode_ratio=boot_ratio(e4, e2), point_ratios=parts,
                                           product=None if np.isnan(prod) else round(float(prod), 3))
    return dict(points=table, episodes=ep_table, tests=tests)


def main(raw):
    rows, meta = load(raw)
    res = dict(meta=meta, a1=a1(rows), counts={f"{e}/{k}": len(v) for (e, k), v in rows.items()})
    (HERE / "results" / "summary.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res["counts"], indent=1))
    print(json.dumps(res["a1"]["tests"], indent=1, default=str))


if __name__ == "__main__":
    main(sys.argv[1])
