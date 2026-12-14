"""Build summary.json from raw shards. Usage: python analyze.py [OUT]."""
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"
MODELS = ["llama4", "llama32", "huginn", "ouro", "regular"]
REREAD = ["llama4", "llama32", "huginn"]
TS = ["0.0", "0.25", "0.5", "0.75", "1.0"]
WIPE, DRAWS, SEED = 8, 10_000, 11039


def load(m):
    d = RAW / m
    g = d / "gate-receipt.json"
    if not g.exists():
        return None, None
    gate = json.loads(g.read_text())
    if not gate.get("passed"):
        return gate, None
    rows = []
    for f in sorted(d.glob("shard-*.json")):
        rows += json.loads(f.read_text())
    sel = json.loads((d / "panel.json").read_text())["selected"]
    gold = {s["id"]: (s["gold"], s["donor_gold"]) for s in sel}
    if len(rows) != len(sel):
        return gate, None
    for r in rows:
        r["gold"], r["donor_gold"] = gold[r["id"]]
    return gate, sorted(rows, key=lambda r: r["id"])


def outcome(r, step):
    top = step[2]
    return "home" if top == r["gold"] else "taken" if top == r["donor_gold"] else "neither"


def boot(x, rng):
    x = np.asarray(x, float)
    m = x[rng.integers(0, len(x), (DRAWS, len(x)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def share(rows, t, idx, kind, rng=None):
    x = [outcome(r, r["post"][t][idx]) == kind for r in rows]
    out = dict(count=int(sum(x)), n=len(x), rate=float(np.mean(x)))
    if rng is not None:
        out["ci95"] = boot(x, rng)
    return out


def build():
    rng = np.random.default_rng(SEED)
    S = dict(models={}, predictions={})
    data = {}
    for m in MODELS:
        gate, rows = load(m)
        if gate is None:
            S["models"][m] = dict(status="not run")
            continue
        info = dict(gate_passed=gate.get("passed"), recipients=gate.get("recipients"), parity_max_error=gate.get("parity", {}).get("max_error"),
                    dtype=gate.get("dtype"))
        if rows is None:
            info["status"] = "gate failed" if not gate.get("passed") else "measure incomplete"
            S["models"][m] = info
            continue
        info["status"] = "measured"
        info["families"] = {f: sum(r["family"] == f for r in rows) for f in sorted({r["family"] for r in rows})}
        T = len(rows[0]["post"]["1.0"])
        info["loops_after_wipe"] = T
        info["curves"] = {t: {k: [share(rows, t, i, k)["rate"] for i in range(T)] for k in ("home", "taken", "neither")} for t in TS}
        if m != "regular":
            info["pre_home"] = [float(np.mean([r["pre"][i][2] == r["gold"] for r in rows])) for i in range(WIPE)]
            def first_home(r, t):
                return next((i + 1 for i, s in enumerate(r["post"][t]) if s[2] == r["gold"]), None)
            info["median_return"] = {}
            for t in TS[1:]:
                f = [first_home(r, t) for r in rows]
                v = sorted(x if x is not None else 10**9 for x in f)
                med = v[len(v) // 2]
                info["median_return"][t] = None if med >= 10**9 else med
            idx24 = 24 - WIPE - 1
            info["at_loop24"] = {t: {k: share(rows, t, idx24, k, rng) for k in ("home", "taken", "neither")} for t in TS}
            info["at_loop64"] = {t: share(rows, t, T - 1, "home", rng) for t in TS}
        else:
            info["at_end"] = {t: {k: share(rows, t, T - 1, k, rng) for k in ("home", "taken", "neither")} for t in TS}
        sf = RAW / m / "swapframe.json"
        if sf.exists() and m != "regular":
            F = json.loads(sf.read_text())
            info["swap_frame_display_only"] = {t: {k: sum(outcome(r, F[r["id"]][t]) == k for r in rows) for k in ("home", "taken", "neither")} for t in TS}
        data[m] = rows
        S["models"][m] = info
    P = S["predictions"]
    M = S["models"]
    if all(M.get(m, {}).get("status") == "measured" for m in REREAD + ["ouro"]):
        rr = {m: M[m]["at_loop24"]["1.0"]["home"]["rate"] for m in REREAD}
        P["H1"] = dict(reread_home_loop24=rr, ouro_home_loop24=M["ouro"]["at_loop24"]["1.0"]["home"]["rate"],
                       supported=all(v >= .9 for v in rr.values()) and M["ouro"]["at_loop24"]["1.0"]["home"]["rate"] <= .1)
        o = M["ouro"]["curves"]["1.0"]["taken"]
        t12, t48 = o[12 - WIPE - 1], o[48 - WIPE - 1]
        P["H2"] = dict(ouro_taken_loop12=t12, ouro_taken_loop48=t48, supported=t12 >= .5 and t48 < t12)
        h3 = {}
        for m in REREAD:
            med = [M[m]["median_return"][t] for t in TS[1:]]
            mono = all(a is not None and b is not None and a <= b for a, b in zip(med, med[1:]))
            h64 = all(M[m]["at_loop64"][t]["rate"] >= .9 for t in TS)
            h3[m] = dict(median_return=med, nondecreasing=mono, home_loop64_all_t=h64)
        oh = [M["ouro"]["at_loop24"][t]["home"]["rate"] for t in TS[1:]]
        P["H3"] = dict(reread=h3, ouro_home_loop24_by_t=oh, ouro_decreasing=all(a > b for a, b in zip(oh, oh[1:])),
                       supported=all(v["nondecreasing"] and v["home_loop64_all_t"] for v in h3.values()) and all(a > b for a, b in zip(oh, oh[1:])))
    if M.get("regular", {}).get("status") == "measured":
        tk = [M["regular"]["at_end"][t]["taken"]["rate"] for t in TS]
        P["H4"] = dict(taken_by_t=tk, supported=all(a <= b for a, b in zip(tk, tk[1:])) and tk[-1] == 1.0)
    return S


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "summary.json"
    path.write_text(json.dumps(build(), indent=1, sort_keys=True) + "\n")
    print("wrote", path)
