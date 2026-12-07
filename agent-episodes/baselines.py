"""Shortcut baselines: uniform random over legal calls, with the worker's episode seeds.

Usage: python baselines.py   (writes results/baselines.json)
A1 decision points report chance as the share of legal calls that score correct. Episodes are averaged over
ROLLOUTS random rollouts per seed.
"""
import json
import random
from collections import defaultdict
from pathlib import Path

from envs import A1KB, A1Episode, A2Episode, A3Episode, a1_points, norm, random_policy, run_policy
from worker import A1_DISTRACTORS, A2_CELLS

HERE = Path(__file__).resolve().parent
ROLLOUTS = 20


def mean(xs):
    return sum(xs) / len(xs) if xs else None


def a1():
    data = json.loads((HERE / "a1_items.json").read_text())
    kb = A1KB(data["kb"])
    chance, success = defaultdict(list), defaultdict(list)
    for k, it in enumerate(data["items"]):
        it = dict(it, demo=data["demo"])
        answers = {norm(a) for a in it["answers"]}
        for d in A1_DISTRACTORS:
            seed = 1000 * k + d
            for p in a1_points(kb, it, d, seed):
                cands = [c for _, c in p["ep"].candidates()]
                gold = p["gold"]
                if gold[0] == "answer" and p["name"] != "CF":
                    ok = [c[0] == "answer" and norm(c[1]) in answers for c in cands]
                else:
                    ok = [tuple(c) == tuple(gold) for c in cands]
                chance[f"{p['name']} d={d}"].append(sum(ok) / len(ok))
            for r in range(ROLLOUTS):
                ep = A1Episode(kb, it, d, seed, extra=[])
                success[f"d={d}"].append(run_policy(ep, random_policy, random.Random(seed * 100 + r))["success"])
    return dict(point_chance={k: mean(v) for k, v in sorted(chance.items())},
                episode_success={k: mean(v) for k, v in sorted(success.items())})


def a2(per=64):
    out = {}
    for h, m in A2_CELLS:
        rows = []
        for k in range(per):
            seed = 10000 * h + 1000 * m + k
            for r in range(ROLLOUTS):
                rows.append(run_policy(A2Episode(h, m, seed), random_policy, random.Random(seed * 100 + r)))
        out[f"h={h} m={m}"] = {f: mean([float(x[f]) for x in rows if x[f] is not None])
                               for f in ("success", "first_booking", "redundant", "premature", "calls")}
    return out


def a3(per=48):
    out = {}
    for T in (1, 2, 4, 8):
        rows = []
        for k in range(per):
            seed = 100 * T + k
            for r in range(ROLLOUTS):
                rows.append(run_policy(A3Episode(T, seed), random_policy, random.Random(seed * 100 + r)))
        out[f"T={T}"] = {f: mean([float(x[f]) for x in rows if x.get(f) is not None])
                         for f in ("success", "errors", "recovered_next", "stopped_early", "calls", "shipped")}
    return out


if __name__ == "__main__":
    res = dict(rollouts=ROLLOUTS, a1=a1(), a2=a2(), a3=a3())
    (HERE / "results" / "baselines.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
