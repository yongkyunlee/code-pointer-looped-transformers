"""Build summary.json from raw/{regular,llama4}/measure.json. Usage: python analyze.py [OUT]."""
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"
DRAWS, SEED, MIN_CELL = 10_000, 11038, 40


def load(m):
    return {r["id"]: r for r in json.loads((RAW / m / "measure.json").read_text())["rows"]}


def boot(x, rng):
    x = np.asarray(x, float)
    idx = rng.integers(0, len(x), (DRAWS, len(x)))
    m = x[idx].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def rate(rows, arm, outcome, rng):
    x = [r[arm]["outcome"] == outcome for r in rows]
    return dict(n=len(x), count=int(sum(x)), rate=float(np.mean(x)), ci95=boot(x, rng))


def arm_block(rows, arm, rng):
    return {o: rate(rows, arm, o, rng) for o in ("counterfactual", "original", "other")}


def build():
    reg, lp = load("regular"), load("llama4")
    gates = {m: json.loads((RAW / m / "gate.json").read_text()) for m in ("regular", "llama4")}
    joint_ids = sorted(set(reg) & set(lp))
    by_rel = {}
    for i in joint_ids:
        by_rel.setdefault(reg[i]["relation"], []).append(i)
    included = sorted(k for k, v in by_rel.items() if len(v) >= MIN_CELL)
    ids = [i for i in joint_ids if reg[i]["relation"] in included]
    R, L = [reg[i] for i in ids], [lp[i] for i in ids]
    rng = np.random.default_rng(SEED)
    out = dict(gates={m: dict(parity_pass=g["parity_pass"], noop_pass=g["noop_pass"], eligible=g["eligible_counts"],
                              unaligned=len(g["excluded_unaligned"]), parity_max_gap=max(x["max_gap"] for x in g["parity"]))
                      for m, g in gates.items()},
               joint_counts={k: len(v) for k, v in sorted(by_rel.items())}, included_relations=included, n_facts=len(ids))
    out["regular"] = {a: arm_block(R, a, rng) for a in [f"single/{l}" for l in range(1, 17)] + [f"prefix/{l}" for l in range(1, 17)]}
    l_arms = ["clean"] + [f"single/{v}" for v in range(1, 5)] + [f"prefix/{k}" for k in range(1, 5)] + \
             [f"cut-single/{v}" for v in range(1, 4)] + [f"cut-only/{v}" for v in range(1, 4)] + ["x8-clean", "x8-single/1", "x8-prefix/8"]
    out["llama4"] = {a: arm_block(L, a, rng) for a in l_arms}
    out["by_relation"] = {rel: dict(
        regular={a: rate([reg[i] for i in by_rel[rel]], a, "counterfactual", rng)["rate"] for a in ("single/1", "single/4", "single/8", "single/12", "prefix/16")},
        llama4={a: rate([lp[i] for i in by_rel[rel]], a, "counterfactual", rng)["rate"] for a in ("single/1", "single/4", "prefix/3", "prefix/4", "cut-single/1", "cut-only/1")})
        for rel in included}
    cf = lambda rows, a: [r[a]["outcome"] == "counterfactual" for r in rows]
    eff = lambda m, a: out[m][a]["counterfactual"]["rate"]
    singles = [eff("llama4", f"single/{v}") for v in range(1, 5)]
    prefix = [eff("llama4", f"prefix/{k}") for k in range(1, 5)]
    first50 = next((k for k, x in enumerate(prefix, 1) if x >= .5), None)
    h2 = np.array(cf(L, "cut-single/1"), float) - np.array(cf(L, "cut-only/1"), float)
    h4 = np.array(cf(L, "x8-single/1"), float) - np.array(cf(L, "single/1"), float)
    reg_single = [eff("regular", f"single/{l}") for l in range(1, 17)]
    out["predictions"] = dict(
        H1=dict(single_visit_efficacy=singles, prefix_efficacy=prefix, first_prefix_reaching_50=first50,
                supported=bool(max(singles) <= .10 and first50 == 4)),
        H2=dict(difference=float(h2.mean()), ci95=boot(h2, rng), supported=bool(h2.mean() >= .50)),
        H3=dict(max_efficacy_layers_1_to_4=max(reg_single[:4]), max_efficacy_layers_12_to_16=max(reg_single[11:]),
                supported=bool(max(reg_single[:4]) >= .60 and max(reg_single[11:]) <= .20)),
        H4=dict(x8_single1=eff("llama4", "x8-single/1"), native_single1=singles[0], difference=float(h4.mean()), ci95=boot(h4, rng),
                supported=bool(h4.mean() <= 0)))
    ex = {}
    for m, arms in (("regular", ("late-all/10-16", "late-pair/10,16")), ("llama4", ("input", "input+prefix/4"))):
        path = RAW / m / "explore.json"
        if path.exists():
            E = {r["id"]: r for r in json.loads(path.read_text())["rows"]}
            rows = [E[i] for i in ids]
            ex[m] = {a: arm_block(rows, a, rng) for a in arms}
    out["exploratory_not_preregistered"] = ex
    fr = "capital/France"
    if fr in lp:
        out["france"] = dict(included=fr in ids, regular={a: reg[fr][a]["outcome"] for a in ("single/1", "single/4", "single/8", "single/12")},
                             llama4={a: dict(outcome=lp[fr][a]["outcome"], visit_diffs=lp[fr][a]["visit_diffs"])
                                     for a in ("clean", "single/1", "single/2", "single/3", "single/4", "prefix/1", "prefix/2", "prefix/3", "prefix/4", "cut-single/1", "cut-only/1")})
    return out


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "summary.json"
    path.write_text(json.dumps(build(), indent=1, sort_keys=True) + "\n")
    print("wrote", path)
