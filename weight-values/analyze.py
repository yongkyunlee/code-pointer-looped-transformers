"""Summaries for the preregistered predictions. Reads results/raw.json, writes results/summary.json."""
import json
import math
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
raw = json.loads((RESULTS / "raw.json").read_text())
LOOPED = ["llama4", "llama8", "llama16", "llama32"]
TYPES = ["q", "k", "v", "o", "gate", "up", "down"]
VALUES = ["rms", "sigma1", "stable_rank", "kurtosis", "outlier_share", "max_over_std"]


def group(name, t, core):
    return [p for p in raw[name]["pairs"].values() if p["type"] == t and (p["part"] == "core_block") == core]


def log_ratio(p, key, name):
    a = p["looped"][key]
    b = raw["regular"][f"{p['source']}/{p['type']}"][key]
    if key == "outlier_share":
        a, b = a + 1e-9, b + 1e-9
    if key == "kurtosis":  # excess kurtosis can be near zero or negative: compare raw kurtosis
        a, b = a + 3, b + 3
    return math.log(a / b)


summary = {"gate": {n: {"failures": sum(g["best"] != g["source"] for g in raw[n]["gate"]),
                        "min_cos_source": min(g["cos_source"] for g in raw[n]["gate"]),
                        "max_cos_other": max(g["cos_next"] for g in raw[n]["gate"])} for n in LOOPED}}

# P1 and P2: relative distance
dist = {}
for n in LOOPED:
    dist[n] = {}
    for t in TYPES:
        c = [p["rel_distance"] for p in group(n, t, True)]
        k = [p["rel_distance"] for p in group(n, t, False)]
        dist[n][t] = {"core_median": median(c), "control_median": median(k), "core_min": min(c),
                      "control_max": max(k), "core_share_above_control_max": sum(x > max(k) for x in c) / len(c)}
    allc = [p["rel_distance"] for p in raw[n]["pairs"].values() if p["part"] == "core_block"]
    allk = [p["rel_distance"] for p in raw[n]["pairs"].values() if p["part"] != "core_block"]
    dist[n]["pooled"] = {"core_median": median(allc), "control_median": median(allk)}
summary["distance"] = dist
summary["P1_types_core_above_control_llama4"] = sum(
    dist["llama4"][t]["core_median"] > dist["llama4"][t]["control_median"] for t in TYPES)
summary["P1_pass"] = summary["P1_types_core_above_control_llama4"] >= 5
cm = [dist[n]["pooled"]["core_median"] for n in LOOPED]
km = [dist[n]["pooled"]["control_median"] for n in LOOPED]
summary["P2"] = {"core_pooled_by_depth": cm, "control_pooled_by_depth": km,
                 "core_increases": all(a < b for a, b in zip(cm, cm[1:])),
                 "core_rel_change": cm[-1] / cm[0] - 1, "control_rel_change": km[-1] / km[0] - 1}
summary["P2_pass"] = summary["P2"]["core_increases"] and summary["P2"]["core_rel_change"] > summary["P2"]["control_rel_change"]

# P3: value ratios
p3 = {}
for key in VALUES:
    p3[key] = {}
    for t in TYPES:
        row = {}
        for n in LOOPED:
            c = [log_ratio(p, key, n) for p in group(n, t, True)]
            k = [log_ratio(p, key, n) for p in group(n, t, False)]
            row[n] = {"core_median": median(c), "control_min": min(k), "control_max": max(k)}
        r4 = row["llama4"]
        outside = r4["core_median"] > r4["control_max"] or r4["core_median"] < r4["control_min"]
        sign = 1 if r4["core_median"] > 0 else -1
        same = sum((row[n]["core_median"] > 0) == (sign > 0) for n in LOOPED)
        row["core_effect"] = bool(outside and same >= 3)
        p3[key][t] = row
summary["P3"] = p3
summary["P3_effects"] = [f"{k}/{t}" for k in VALUES for t in TYPES if p3[k][t]["core_effect"]]

# norms, descriptive
summary["norm_gain_ratio"] = {n: {part: median(
    raw[n]["norms"][k][g] / raw["regular_norms"][str(raw[n]["norms"][k]["source"])][g]
    for k in raw[n]["norms"] if (k.startswith("core_block")) == (part == "core") for g in ("norm_1", "norm_2"))
    for part in ("core", "control")} for n in LOOPED}

(RESULTS / "summary.json").write_text(json.dumps(summary, indent=1))
print(json.dumps({k: summary[k] for k in ("gate", "P1_types_core_above_control_llama4", "P1_pass", "P2", "P2_pass",
                                           "P3_effects", "norm_gain_ratio")}, indent=1))
for n in LOOPED:
    print(n, {t: (round(dist[n][t]["core_median"], 3), round(dist[n][t]["control_median"], 3),
                  dist[n][t]["core_share_above_control_max"]) for t in TYPES})
for key in VALUES:
    print(key, {t: round(p3[key][t]["llama4"]["core_median"], 3) for t in TYPES},
          {t: (round(p3[key][t]["llama4"]["control_min"], 3), round(p3[key][t]["llama4"]["control_max"], 3)) for t in TYPES})
