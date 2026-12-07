"""Analyze A1-A4 rows from the Kaggle run against the preregistered measures.

Usage: python analyze.py RAW_DIR   (RAW_DIR holds <model>.jsonl; writes results/summary.json)
Rows: unzip results/agent-episodes-raw.zip and pass agent-episodes-raw. Huginn's rows and rerun-gpu1.log come from the
rerun; run1-oom/ holds the first Huginn run, which ran out of memory before any episode.
Intervals: 95% paired bootstrap over items (A1) or episodes (A2, A3), 10,000 resamples, seed 0.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from envs import fmt

HERE = Path(__file__).resolve().parent
B = 10000
RNG = np.random.default_rng(0)
OURO = ("ouro14", "ouro26")
A2_PAIRS = {"ouro14": (4, 2), "ouro26": (4, 2), "huginn": (32, 8)}   # A2a/A2b: (higher, lower) loop counts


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
                rows[(r["exp"], r["kind"])].append(r)
            else:
                meta.setdefault(f.stem, []).append({k: v for k, v in r.items() if k not in ("steps",)})
    return rows, meta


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


# ------------------------------------------------------------------ A2
def a2(rows):
    eps = rows[("a2", "episode")]
    cell = defaultdict(list)
    by = {}
    for r in eps:
        s = r["summary"]
        cell[(r["model"], r["h"], r["m"], r["depth"])].append(s)
        by[(r["model"], r["h"], r["m"], r["depth"], r["seed"])] = s
    table = {}
    for (m, h, mm, dep), ss in sorted(cell.items()):
        table[f"{m} h={h} m={mm} @{dep}"] = dict(
            success=pct(np.mean([s["success"] for s in ss])),
            first_booking=pct(np.mean([s["first_booking"] is True for s in ss])),
            redundant=round(float(np.mean([s["redundant"] for s in ss])), 2),
            premature=round(float(np.mean([s["premature"] for s in ss])), 2),
            calls=round(float(np.mean([s["calls"] for s in ss])), 2), n=len(ss))
    tests = {}
    for m, (hi, lo) in A2_PAIRS.items():
        if m == "huginn":            # Huginn's rows came from a later run; keep the other intervals' draws unchanged
            state = RNG.bit_generator.state
        # A2a: m=0 first-booking gain by h, and slope over h
        gains, per_h = {}, {}
        for h in (1, 2, 3, 4, 6):
            seeds = sorted(k[4] for k in by if k[:4] == (m, h, 0, hi) and (m, h, 0, lo, k[4]) in by)
            g = [float(by[(m, h, 0, hi, s)]["first_booking"] is True) - float(by[(m, h, 0, lo, s)]["first_booking"]
                                                                                is True) for s in seeds]
            if g:
                gains[h] = boot(g)
                per_h[h] = np.asarray(g)
        if len(per_h) >= 2:
            hs = np.array(sorted(per_h))
            slopes = []
            for _ in range(2000):
                ys = [per_h[h][RNG.integers(0, len(per_h[h]), len(per_h[h]))].mean() for h in hs]
                slopes.append(np.polyfit(hs, ys, 1)[0])
            ys = [per_h[h].mean() for h in hs]
            tests[f"A2a {m}"] = dict(gain_by_h=gains, slope=round(float(np.polyfit(hs, ys, 1)[0]), 4),
                                     slope_lo=round(float(np.percentile(slopes, 2.5)), 4),
                                     slope_hi=round(float(np.percentile(slopes, 97.5)), 4))
        # A2b: redundant lookups at the higher depth minus the lower, against h - m
        red = defaultdict(list)
        for k, s in by.items():
            if k[0] == m and k[3] == hi and (m, k[1], k[2], lo, k[4]) in by:
                red[k[1] - k[2]].append(s["redundant"] - by[(m, k[1], k[2], lo, k[4])]["redundant"])
        tests[f"A2b {m}"] = {hm: boot(v) for hm, v in sorted(red.items())}
        if m == "huginn":
            RNG.bit_generator.state = state
    # A2c: regular vs r4@8, m=0
    tests["A2c"] = {mod: {h: table.get(f"{mod} h={h} m=0 @{dep}", {}).get("success")
                          for h in (1, 2, 3, 4, 6)} for mod, dep in (("regular", 1), ("r4", 8), ("r4", 4))}
    return dict(cells=table, tests=tests)


# ------------------------------------------------------------------ A3 and A4-2
def a3(rows):
    eps = rows[("a3", "episode")]
    cell = defaultdict(list)
    by = {}
    for r in eps:
        key = (r["model"], r["arm"], r["depth"], r["T"])
        cell[key].append(r)
        by[key + (r["seed"],)] = r
    table = {}
    for (m, arm, dep, T), rs in sorted(cell.items()):
        ss = [r["summary"] for r in rs]
        err = sum(s["errors"] for s in ss)
        table[f"{m} {arm} @{dep} T={T}"] = dict(
            success=pct(np.mean([s["success"] for s in ss])), shipped=round(float(np.mean([s["shipped"] for s in ss])), 2),
            errors=round(float(np.mean([s["errors"] for s in ss])), 2),
            recovery=pct(sum(s["recovered_next"] for s in ss) / err) if err else None,
            stopped_early=pct(np.mean([s["stopped_early"] for s in ss])),
            no_stop=pct(np.mean([s["no_stop"] for s in ss])),
            calls=round(float(np.mean([s["calls"] for s in ss])), 2),
            tokens=round(float(np.mean([r["tokens"] for r in rs]))),
            block_tokens=round(float(np.mean([r["block_tokens"] for r in rs]))), n=len(rs))
    tests = {}
    for m in OURO:
        ratios, rec = {}, {}
        for T in (1, 2, 4, 8):
            seeds = sorted(k[4] for k in by if k[:4] == (m, "fixed", 4, T) and (m, "fixed", 2, T, k[4]) in by)
            a = [float(by[(m, "fixed", 4, T, s)]["summary"]["success"]) for s in seeds]
            b = [float(by[(m, "fixed", 2, T, s)]["summary"]["success"]) for s in seeds]
            ratios[T] = dict(ratio=boot_ratio(a, b), diff=boot(np.subtract(a, b)))
            for dep in (2, 4):
                ss = [by[(m, "fixed", dep, T, s)]["summary"] for s in seeds]
                e = sum(s["errors"] for s in ss)
                rec[f"T={T} @{dep}"] = pct(sum(s["recovered_next"] for s in ss) / e) if e else None
        tests[f"A3a {m}"] = ratios
        tests[f"A3c {m} recovery"] = rec
        # A3b: thinking at 2 vs fixed 4
        tests[f"A3b {m}"] = {T: dict(think2=table.get(f"{m} think @2 T={T}"), fixed4=table.get(f"{m} fixed @4 T={T}"))
                             for T in (1, 2, 4)}
        # A4-2: rule arm vs fixed 4 and 2
        out = {}
        for T in (2, 4):
            rule, f4, f2 = (table.get(f"{m} rule @4 T={T}"), table.get(f"{m} fixed @4 T={T}"),
                            table.get(f"{m} fixed @2 T={T}"))
            if rule and f4:
                out[T] = dict(rule=rule["success"], fixed4=f4["success"], fixed2=f2 and f2["success"],
                              success_share=round(rule["success"] / f4["success"], 3) if f4["success"] else None,
                              cost_share=round(rule["block_tokens"] / f4["block_tokens"], 3))
        tests[f"A4-2 {m}"] = out
    tests["A3d"] = {T: dict(r4_4=table.get(f"r4 fixed @4 T={T}", {}).get("success"),
                            regular=table.get(f"regular fixed @1 T={T}", {}).get("success")) for T in (1, 2, 4, 8)}
    return dict(cells=table, tests=tests)


# ------------------------------------------------------------------ A4-1 settle map
def settle(pick):
    """First loop (1-based) from which the restricted argmax equals the final pick through the last loop."""
    k = len(pick)
    while k > 0 and pick[k - 1]:
        k -= 1
    return k + 1


def a4_settle(rows, tokenizers):
    out = {}
    for m in OURO:
        tok = tokenizers.get(m)
        groups = defaultdict(list)

        def add(call, branches, role):
            text = " " + fmt(*call) + "\n"
            ids = tok.encode(text, add_special_tokens=False) if tok else None
            for br in branches:
                if "loop_pick" not in br:
                    continue
                if ids is not None:
                    prefix = tok.decode(ids[:br["pos"]])
                    part = "tool name" if "(" not in prefix else role
                else:
                    part = role
                groups[part].append(settle(br["loop_pick"]))

        for r in rows[("a1", "point")]:
            if r["model"] == m and r["depth"] == 4:
                role = "copied" if r["point"] in ("D0", "E") else "joined" if r["point"] in ("D1", "D3") else "other"
                add(r["call"], r["branches"], role)
        for r in rows[("a2", "episode")]:
            if r["model"] == m and r["depth"] == 4:
                known = r["h"] - r["m"]
                for st in r["steps"]:
                    c = st["call"]
                    role = "copied" if c[0] == "get_order" else (
                        "joined" if c[0] == "book_shipment" and known >= 1 else "other")
                    add(c, st["branches"], role)
        out[m] = {k: dict(n=len(v), mean=round(float(np.mean(v)), 3),
                          dist={s: pct(np.mean(np.asarray(v) == s)) for s in (1, 2, 3, 4)})
                  for k, v in sorted(groups.items())}
    return out


def main(raw):
    rows, meta = load(raw)
    tokenizers = {}
    try:
        from transformers import AutoTokenizer
        from engine import SPECS
        for m in OURO:
            s = SPECS[m]
            tokenizers[m] = AutoTokenizer.from_pretrained(s["repo"], revision=s["revision"], trust_remote_code=True)
    except Exception as e:                       # noqa: BLE001
        print("tokenizer unavailable; tool-name split skipped:", e)
    res = dict(meta=meta, a1=a1(rows), a2=a2(rows), a3=a3(rows), a4_settle=a4_settle(rows, tokenizers),
               counts={f"{e}/{k}": len(v) for (e, k), v in rows.items()})
    (HERE / "results" / "summary.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res["counts"], indent=1))
    for exp in ("a1", "a2", "a3"):
        print(json.dumps(res[exp]["tests"], indent=1, default=str))
    print(json.dumps(res["a4_settle"], indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
