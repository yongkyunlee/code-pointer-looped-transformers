"""Selection diagnostics for H1 (not preregistered).

For each looped model and source: one-hop accuracy on the eligible groups by depth (eligibility is
fixed at native depth), and the conditional rate P(two-hop correct at d | both one-hop correct at d).
Usage: python diagnose.py RAW_DIR [RAW_DIR ...]  (writes results/diagnostics.json)
"""
import json
from pathlib import Path
import sys

import numpy as np

from analyze import HERE, RNG, ci, load_items

BOOT = 5000


def main():
    items = load_items()
    out = {}
    for raw in sys.argv[1:]:
        for p in sorted(Path(raw).glob("*.json")):
            j = json.loads(p.read_text())
            depths, native = j["meta"]["spec"]["depths"], j["meta"]["spec"]["native"]
            if len(depths) == 1:
                continue
            rows = {r["id"]: set(r["correct"]) for r in j["rows"]}
            for source in ("twohopfact", "compceleb"):
                gs = sorted({x["group"] for x in items if x["source"] == source and x["kind"] == "two"
                             and x["id"] in rows})
                if not gs:
                    continue
                c = {k: np.array([[d in rows[f"{g}-{k}"] for d in depths] for g in gs]) for k in ("hop1", "hop2", "two")}
                both = c["hop1"] & c["hop2"]
                elig = both[:, depths.index(native)]
                cond = [(c["two"][:, i] & both[:, i]).sum() / max(1, both[:, i].sum()) for i in range(len(depths))]
                n_both = both.sum(0)
                hi = depths.index(native)
                changes = {}
                for lo in sorted({0, 1}):
                    if lo >= hi:
                        continue
                    boots = []
                    for _ in range(BOOT):
                        k = RNG.integers(0, len(gs), len(gs))
                        b, t = both[k], c["two"][k]
                        r = [(t[:, i] & b[:, i]).sum() / max(1, b[:, i].sum()) for i in (lo, hi)]
                        boots.append(r[1] - r[0])
                    changes[f"{depths[lo]}->{native}"] = dict(change=float(cond[hi] - cond[lo]), ci95=ci(boots))
                rec = dict(eligible=int(elig.sum()),
                           onehop_on_eligible={str(d): float((c["hop1"][elig, i].mean() + c["hop2"][elig, i].mean()) / 2)
                                               for i, d in enumerate(depths)},
                           both_on_eligible={str(d): float(both[elig, i].mean()) for i, d in enumerate(depths)},
                           conditional={str(d): float(cond[i]) for i, d in enumerate(depths)},
                           n_both={str(d): int(n_both[i]) for i, d in enumerate(depths)},
                           conditional_changes=changes)
                key = f"{Path(raw).name}/{j['meta']['model']}/{source}"
                out[key] = rec
                f = lambda d: " ".join(f"{k}:{100 * v:5.1f}" for k, v in d.items())
                print(f"== {key}  eligible {rec['eligible']}")
                print(f"  one-hop on eligible     {f(rec['onehop_on_eligible'])}")
                print(f"  both one-hop, eligible  {f(rec['both_on_eligible'])}")
                print(f"  P(two | both at d)      {f(rec['conditional'])}")
                print(f"  n(both at d)            " + " ".join(f"{k}:{v:5d}" for k, v in rec['n_both'].items()))
                for span, v in changes.items():
                    print(f"  conditional change {span}: {100 * v['change']:.1f} "
                          f"CI [{100 * v['ci95'][0]:.1f}, {100 * v['ci95'][1]:.1f}]")
    (HERE / "results" / "diagnostics.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
