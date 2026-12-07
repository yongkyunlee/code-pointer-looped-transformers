"""Analyze A5 rows against the preregistered measures.

Usage: python analyze.py RAW_DIR [A2_RAW_DIR]   (writes results/summary.json)
Rows: unzip results/agent-derived-calls-raw.zip and ../agent-episodes/results/agent-episodes-raw.zip, then pass
agent-derived-calls-raw and agent-episodes-raw. run1-oom/ holds the first Ouro-2.6B run, which ran out of memory.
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


def boot(v):
    v = np.asarray(v, float)
    if not len(v):
        return None
    m = v[RNG.integers(0, len(v), (B, len(v)))].mean(1)
    return dict(mean=round(100 * float(v.mean()), 1), lo=round(100 * float(np.percentile(m, 2.5)), 1),
                hi=round(100 * float(np.percentile(m, 97.5)), 1), n=len(v))


def settle(pick):
    k = len(pick)
    while k > 0 and pick[k - 1]:
        k -= 1
    return k + 1


def main(raw, a2raw=None):
    rows = [json.loads(l) for f in sorted(Path(raw).glob("*.jsonl")) for l in f.open()]
    meta = [r for r in rows if r.get("kind") != "point"]
    pts = [r for r in rows if r.get("kind") == "point"]
    by = {(r["model"], r["exp"], r["arm"], r["level"], r["depth"], r["item"]): r for r in pts}
    acc = defaultdict(list)
    for r in pts:
        acc[(r["model"], r["exp"], r["arm"], r["level"], r["depth"])].append(r["correct"])
    table = {" ".join(map(str, k)): round(100 * float(np.mean(v)), 1) for k, v in sorted(acc.items())}
    tests = {}

    def gain(m, exp, arm, level, hi=4, lo=2):
        items = sorted({k[5] for k in by if k[:5] == (m, exp, arm, level, hi) and (m, exp, arm, level, lo, k[5]) in by})
        return {it: float(by[(m, exp, arm, level, hi, it)]["correct"]) - float(by[(m, exp, arm, level, lo, it)]["correct"])
                for it in items}

    for m in OURO:
        # A5a: chain hidden gain by h and slope
        per = {h: gain(m, "chain", "hidden", h) for h in (1, 2, 3, 4, 6)}
        per = {h: np.array(list(v.values())) for h, v in per.items() if v}
        if len(per) >= 2:
            hs = np.array(sorted(per))
            slope = np.polyfit(hs, [per[h].mean() for h in hs], 1)[0]
            bs = [np.polyfit(hs, [per[h][RNG.integers(0, len(per[h]), len(per[h]))].mean() for h in hs], 1)[0]
                  for _ in range(2000)]
            tests[f"A5a {m}"] = dict(gain_by_h={int(h): boot(per[h]) for h in hs}, slope_pts_per_hop=round(100 * slope, 2),
                                     lo=round(100 * float(np.percentile(bs, 2.5)), 2),
                                     hi=round(100 * float(np.percentile(bs, 97.5)), 2))
        # A5b: ops hidden gain at k=3 minus k=1
        g3, g1 = gain(m, "ops", "hidden", 3), gain(m, "ops", "hidden", 1)
        both = sorted(set(g3) & set(g1))
        tests[f"A5b {m}"] = dict(gain_k={k: boot(list(gain(m, "ops", "hidden", k).values())) for k in (0, 1, 2, 3)},
                                 k3_minus_k1=boot([g3[i] - g1[i] for i in both]))
        # A5c: hidden minus written gain
        out = {}
        for exp, levels in (("chain", (3, 4, 6)), ("ops", (2, 3))):
            for lv in levels:
                gh, gw = gain(m, exp, "hidden", lv), gain(m, exp, "written", lv)
                its = sorted(set(gh) & set(gw))
                out[f"{exp} {lv}"] = boot([gh[i] - gw[i] for i in its])
        tests[f"A5c {m}"] = out
        # A5d: lure share of errors in ops
        lure = {}
        for k in (1, 2, 3):
            for dep in (2, 4):
                errs = [r for kk, r in by.items() if kk[:5] == (m, "ops", "hidden", k, dep) and not r["correct"]]
                if errs:
                    lure[f"k={k} @{dep}"] = dict(errors=len(errs), dropped_one=round(100 * np.mean(
                        [r["lure"] == f"k{k - 1}" for r in errs]), 1))
        tests[f"A5d {m}"] = lure
        # A5e: settle loop of the argument's last branching token, depth 4
        st = defaultdict(list)
        for kk, r in by.items():
            if kk[0] == m and kk[4] == 4 and kk[2] == "hidden":
                brs = [b for b in r["branches"] if "loop_pick" in b]
                if brs:
                    st[f"{kk[1]} {kk[3]}"].append(settle(brs[-1]["loop_pick"]))
        tests[f"A5e {m}"] = {k: dict(mean=round(float(np.mean(v)), 2), n=len(v)) for k, v in sorted(st.items())}
    # A5g
    tests["A5g"] = {f"{exp} {lv}": {f"{m}@{d}": table.get(f"{m} {exp} hidden {lv} {d}")
                                    for m, d in (("r4", 4), ("r4", 8), ("regular", 1), ("qwen", 1))}
                    for exp, lv in (("chain", 4), ("chain", 6), ("ops", 2), ("ops", 3))}
    # A5f: forced vs A2 free arm on shared seeds
    if a2raw:
        free = {}
        for f in Path(a2raw).glob("*.jsonl"):
            for l in f.open():
                r = json.loads(l)
                if r.get("exp") == "a2" and r.get("kind") == "episode" and r["m"] == 0:
                    free[(r["model"], r["h"], r["depth"], r["seed"])] = r["summary"]["first_booking"] is True
        out = {}
        for (m, exp, arm, lv, dep, it), r in by.items():
            if exp == "chain" and arm == "hidden" and (m, lv, dep, r["seed"]) in free:
                out.setdefault(f"{m} h={lv} @{dep}", []).append((r["correct"], free[(m, lv, dep, r["seed"])]))
        tests["A5f"] = {k: dict(forced=round(100 * np.mean([a for a, _ in v]), 1),
                                free_first_booking=round(100 * np.mean([b for _, b in v]), 1), n=len(v))
                        for k, v in sorted(out.items())}
    res = dict(meta=meta, accuracy=table, tests=tests)
    (HERE / "results" / "summary.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(tests, indent=1, default=str))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
