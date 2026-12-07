"""Score the P2 Kaggle run against PREREGISTRATION.md: floor gate, H1 to H4.

Usage: python analyze.py [RAW_DIR [OUT_JSON]]
RAW_DIR defaults to raw/two-hop-raw (unpacked from two-hop-facts-results.zip); OUT_JSON to results/results.json.
Sources with no rows in RAW_DIR (for example PopQA in the thf3 rerun) are skipped.
"""
import gzip
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
BOOT = 10000
RNG = np.random.default_rng(20261205)
SOURCES = {"twohopfact": "TwoHopFact", "compceleb": "Compositional Celebrities"}


def load_items():
    return [json.loads(l) for l in gzip.decompress((HERE / "items.jsonl.gz").read_bytes()).decode().splitlines()]


def acc(mask):
    return float(mask.mean()) if mask.size else float("nan")


def ci(samples):
    return [float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))]


def two_hop_table(rows, items, source, depths, native, low):
    """Per-group correctness arrays for one source: hop1, hop2, two at every depth."""
    groups = sorted({x["group"] for x in items if x["source"] == source and x["kind"] == "two" and x["answers"]
                     and x["id"] in rows})
    got = {d: {k: np.zeros(len(groups), bool) for k in ("hop1", "hop2", "two")} for d in depths}
    for j, g in enumerate(groups):
        for k in ("hop1", "hop2", "two"):
            done = set(rows.get(f"{g}-{k}", {}).get("correct", ()))
            for d in depths:
                got[d][k][j] = d in done
    return groups, got


def h1_stats(got, native, low, idx):
    elig = got[native]["hop1"][idx] & got[native]["hop2"][idx]
    two_n = acc(got[native]["two"][idx][elig])
    two_l = acc(got[low]["two"][idx][elig])
    one = lambda d: acc(np.concatenate([got[d]["hop1"][idx], got[d]["hop2"][idx]]))
    d_two, d_one = two_n - two_l, one(native) - one(low)
    return dict(eligible=int(elig.sum()), two_native=two_n, two_low=two_l, d_two=d_two,
                one_native=one(native), one_low=one(low), d_one=d_one, h1=d_two - d_one)


def model_report(meta, rows, items):
    depths, native = meta["spec"]["depths"], meta["spec"]["native"]
    low = min(depths)
    rep = dict(model=meta["model"], native=native, depths=depths, readout_gate=meta["gate_passed"])
    for source in SOURCES:
        groups, got = two_hop_table(rows, items, source, depths, native, low)
        if not groups:
            continue
        all_idx = np.arange(len(groups))
        elig = got[native]["hop1"] & got[native]["hop2"]
        by_depth = {str(d): dict(hop1=acc(got[d]["hop1"]), hop2=acc(got[d]["hop2"]),
                                 two_eligible=acc(got[d]["two"][elig]), two_all=acc(got[d]["two"]))
                    for d in depths}
        best_two = max(v["two_eligible"] for v in by_depth.values())
        s = dict(groups=len(groups), eligible=int(elig.sum()), by_depth=by_depth,
                 floor_gate=bool(elig.sum() >= 150 and best_two >= 0.10),
                 compositionality_gap_native=1 - by_depth[str(native)]["two_eligible"])
        if len(depths) > 1:
            point = h1_stats(got, native, low, all_idx)
            boots = np.array([h1_stats(got, native, low, RNG.integers(0, len(groups), len(groups)))["h1"]
                              for _ in range(BOOT)])
            s["h1"] = dict(point, low_depth=low, ci95=ci(boots))
            # H3: bridge before answer, on two-hop prompts correct at native depth
            before = tie = after = 0
            for g in groups:
                r = rows.get(f"{g}-two")
                if not r or native not in r["correct"] or "ranks" not in r:
                    continue
                rk = r["ranks"]
                b = min(depths, key=lambda d: (rk[str(d)][0], d))
                a = min(depths, key=lambda d: (rk[str(d)][1], d))
                before += b < a
                tie += b == a
                after += b > a
            n = before + tie + after
            s["h3"] = dict(n=n, bridge_first=before, same_depth=tie, answer_first=after,
                           bridge_first_share=before / n if n else float("nan"))
        rep[source] = s
    # H2: PopQA rare tercile
    pq = [x for x in items if x["source"] == "popqa" and x["id"] in rows]
    rep["popqa"] = {}
    for terc in ("rare", "middle", "popular") if pq else ():
        ids = [x["id"] for x in pq if x["tercile"] == terc]
        m = {d: np.array([d in rows[i]["correct"] for i in ids]) for d in depths}
        t = dict(n=len(ids), by_depth={str(d): acc(m[d]) for d in depths})
        if len(depths) > 1:
            t["d_native_low"] = acc(m[native]) - acc(m[low])
            boots = []
            for _ in range(BOOT):
                k = RNG.integers(0, len(ids), len(ids))
                boots.append(acc(m[native][k]) - acc(m[low][k]))
            t["ci95"] = ci(boots)
        rep["popqa"][terc] = t
    return rep


def main():
    raw = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "raw" / "two-hop-raw"
    dest = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "results" / "results.json"
    items = [x for x in load_items()]
    out = {}
    for p in sorted(raw.glob("*.json")):
        j = json.loads(p.read_text())
        rows = {r["id"]: r for r in j["rows"]}
        out[j["meta"]["model"]] = model_report(j["meta"], rows, items)
    dest.write_text(json.dumps(out, indent=1))

    pct = lambda v: f"{100 * v:5.1f}"
    for name, r in out.items():
        print(f"\n== {name}  native {r['native']}  depths {r['depths']}  readout gate {r['readout_gate']}")
        for source, label in SOURCES.items():
            if source not in r:
                continue
            s = r[source]
            line = " ".join(f"{d}:{pct(v['two_eligible'])}" for d, v in s["by_depth"].items())
            one = " ".join(f"{d}:{pct((v['hop1'] + v['hop2']) / 2)}" for d, v in s["by_depth"].items())
            print(f"  {label}: eligible {s['eligible']}/{s['groups']}  floor gate {s['floor_gate']}  "
                  f"gap@native {pct(s['compositionality_gap_native'])}")
            print(f"    two-hop (eligible) {line}")
            print(f"    one-hop (all)      {one}")
            if "h1" in s:
                h = s["h1"]
                print(f"    H1 {pct(h['h1'])} pts  CI [{pct(h['ci95'][0])}, {pct(h['ci95'][1])}]  "
                      f"(two {pct(h['d_two'])}, one {pct(h['d_one'])}, low depth {h['low_depth']})")
                h3 = s["h3"]
                print(f"    H3 bridge first {h3['bridge_first']}/{h3['n']}  same {h3['same_depth']}  "
                      f"answer first {h3['answer_first']}")
        for terc, t in r["popqa"].items():
            extra = (f"  native-low {pct(t['d_native_low'])} CI [{pct(t['ci95'][0])}, {pct(t['ci95'][1])}]"
                     if "d_native_low" in t else "")
            print(f"  PopQA {terc:7s} " + " ".join(f"{d}:{pct(v)}" for d, v in t["by_depth"].items()) + extra)


if __name__ == "__main__":
    main()
