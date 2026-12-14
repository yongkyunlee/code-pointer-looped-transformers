"""M14 analysis: side-by-side (P1-P3), corrupted steps (P4-P5), probes (T3). Writes summary.json."""
import json
from pathlib import Path

import torch

import tasks
from prepare import vocab

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
CFG = json.loads((HERE / "config.json").read_text())
MODELS = ["ouro", "llama4", "regular"]
LOOPED = ["ouro", "llama4"]
TRAINED = {"ouro": 4, "llama4": 4, "regular": 16}


def passes(m, r):
    return 16 if m == "regular" else (24 * r if m == "ouro" else 8 + 6 * r)


def load(m, stage):
    p = RAW / m / f"{stage}.json"
    return json.loads(p.read_text()) if p.exists() else None


tok = {m: vocab(m) for m in MODELS}


def ids(m, s):
    return tok[m].encode(s, add_special_tokens=False).ids


digit_ids = {m: [ids(m, str(i))[-1] for i in range(10)] for m in MODELS}
summary = {}

# ---------------------------------------------------------------- side by side
side = {}
for m in MODELS:
    rec = load(m, "side")
    if rec is None:
        continue
    s = {"direct": {}, "written": {}, "compute": {}}
    for d in CFG["side"]["direct_depths"][m]:
        by_k = {}
        for k in CFG["side"]["ks"]:
            rows = [r for r in rec["direct"] if r["k"] == k]
            by_k[k] = sum(r["top"][str(d)] == digit_ids[m][r["values"][-1]] for r in rows) / len(rows)
        rows = [r for r in rec["direct"] if r["k"] >= 4]
        pooled = sum(r["top"][str(d)] == digit_ids[m][r["values"][-1]] for r in rows) / len(rows)
        prompt = sum(len(ids(m, tasks.direct_prompt(r))) for r in rec["direct"]) / len(rec["direct"])
        s["direct"][d] = {"by_k": by_k, "k4_8": pooled,
                          "longest_k_50": max([k for k in by_k if by_k[k] >= 0.5], default=0),
                          "compute_per_answer": (prompt + 1) * passes(m, d)}
    for d, rows_all in rec.get("written", {}).items():
        d = int(d)
        by_k, steps_ok = {}, {}
        for k in CFG["side"]["ks"]:
            rows = [r for r in rows_all if r["k"] == k]
            by_k[k] = sum(r["answer"] == r["values"][-1] for r in rows) / len(rows)
            steps_ok[k] = sum(r["work"] == r["values"][1:] for r in rows) / len(rows)
        rows = [r for r in rows_all if r["k"] >= 4]
        pooled = sum(r["answer"] == r["values"][-1] for r in rows) / len(rows)
        comp = sum((r["prompt_tokens"] + r["generated_tokens"]) * passes(m, d) for r in rows_all) / len(rows_all)
        # answer correct but written steps wrong, and the reverse
        mismatch = sum((r["answer"] == r["values"][-1]) != (r["work"] == r["values"][1:]) for r in rows_all) / len(rows_all)
        s["written"][d] = {"by_k": by_k, "steps_correct_by_k": steps_ok, "k4_8": pooled, "compute_per_answer": comp,
                           "answer_vs_steps_mismatch": mismatch,
                           "mean_generated_tokens": sum(r["generated_tokens"] for r in rows_all) / len(rows_all)}
    side[m] = s
summary["side"] = side

pred = {}
for m in LOOPED:
    if m not in side or 4 not in side[m]["written"]:
        continue
    w4 = side[m]["written"][4]["k4_8"]
    d4 = side[m]["direct"][4]["k4_8"]
    best = max(v["k4_8"] for v in side[m]["direct"].values())
    pred[m] = {"P1_gap_points": 100 * (w4 - d4), "P1_pass": w4 - d4 >= 0.30,
               "P2_best_direct": best, "P2_written4": w4, "P2_pass": best < w4 / 2}
if "llama4" in side and 32 in side["llama4"]["direct"]:
    a, b = side["llama4"]["direct"][32]["k4_8"], side["llama4"]["direct"][4]["k4_8"]
    pred["P3"] = {"direct32": a, "direct4": b, "pass": abs(a - b) <= 0.10}

# ---------------------------------------------------------------- corrupted steps
t2 = {}
for m in MODELS:
    rec = load(m, "t2")
    if rec is None:
        continue
    t2[m] = {}
    for d in CFG["t2"]["depths"][m]:
        cor = [r for r in rec["rows"] if r["kind"] == "corrupt"]
        cle = [r for r in rec["rows"] if r["kind"] == "clean"]
        fw = sum(r["top"][str(d)] == digit_ids[m][r["written"][r["k"]]] for r in cor) / len(cor)
        fp = sum(r["top"][str(d)] == digit_ids[m][r["values"][r["k"]]] for r in cor) / len(cor)
        ca = sum(r["top"][str(d)] == digit_ids[m][r["values"][r["k"]]] for r in cle) / len(cle)
        t2[m][d] = {"follows_writing": fw, "follows_problem": fp, "other": 1 - fw - fp, "clean_accuracy": ca,
                    "n_corrupt": len(cor)}
summary["t2"] = t2
for m in LOOPED:
    if m in t2:
        a1, a4 = t2[m][1]["follows_writing"], t2[m][4]["follows_writing"]
        pred.setdefault(m, {})
        pred[m].update({"P4_follow4": a4, "P4_pass": a4 >= 0.70, "P5_drop_1_to_4_points": 100 * (a1 - a4),
                        "P5_pass": (a1 - a4) < 0.10})
        if m == "llama4":
            a16 = t2[m][16]["follows_writing"]
            pred[m].update({"P5_drop_4_to_16_points": 100 * (a4 - a16), "P5_pass": pred[m]["P5_pass"] and (a4 - a16) < 0.10})
summary["predictions"] = pred


# ---------------------------------------------------------------- probes
def probe(xtr, ytr, xte, yte, classes=10, wd=1e-3, seed=0):
    torch.manual_seed(seed)
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
    xtr, xte = (xtr - mu) / sd, (xte - mu) / sd
    W = torch.zeros(xtr.shape[1], classes, requires_grad=True)
    b = torch.zeros(classes, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(xtr @ W + b, ytr) + wd * W.pow(2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return ((xte @ W + b).argmax(-1) == yte).float().mean().item()


t3 = {}
for m in MODELS:
    rec = load(m, "t3")
    pt = RAW / m / "t3_states.pt"
    if rec is None or not pt.exists():
        continue
    data = torch.load(pt)
    assert data["ids"] == [r["id"] for r in rec["rows"]]
    X = data["states"].float()  # items x depth x hidden
    rows = rec["rows"]
    train = []
    for k in CFG["t3"]["ks"]:
        idx = [i for i, r in enumerate(rows) if r["k"] == k]
        cut = int(0.75 * len(idx))
        train += [(i, True) for i in idx[:cut]] + [(i, False) for i in idx[cut:]]
    tr = torch.tensor([i for i, t in train if t])
    te = torch.tensor([i for i, t in train if not t])
    targets = {"start a": [r["values"][0] for r in rows], "first step b": [r["values"][1] for r in rows],
               "input to last step": [r["values"][r["k"] - 1] for r in rows],
               "final answer": [r["values"][r["k"]] for r in rows]}
    g = torch.Generator().manual_seed(7)
    perm = torch.randperm(len(tr), generator=g)
    t3[m] = {"depths": {}, "model_direct": {}}
    for d in CFG["t3"]["depths"][m]:
        res = {}
        for name, y in targets.items():
            y = torch.tensor(y)
            acc = probe(X[tr, d - 1], y[tr], X[te, d - 1], y[te])
            sh = probe(X[tr, d - 1], y[tr][perm], X[te, d - 1], y[te])
            res[name] = {"probe": acc, "shuffled": sh, "readable": acc - sh >= 0.20}
        t3[m]["depths"][d] = res
        t3[m]["model_direct"][d] = sum(rows[i]["top"][str(d)] == digit_ids[m][rows[i]["values"][-1]]
                                       for i in te.tolist()) / len(te)
        print(m, d, {k: round(v["probe"], 2) for k, v in res.items()}, "model", round(t3[m]["model_direct"][d], 2),
              flush=True)
summary["t3"] = t3

(HERE / "summary.json").write_text(json.dumps(summary, indent=1))
print(json.dumps(pred, indent=1))
for m in side:
    print(m, "direct k4-8:", {d: round(v["k4_8"], 3) for d, v in side[m]["direct"].items()},
          "written k4-8:", {d: round(v["k4_8"], 3) for d, v in side[m]["written"].items()})
for m in t2:
    print(m, {d: (round(v["follows_writing"], 2), round(v["follows_problem"], 2), round(v["clean_accuracy"], 2))
              for d, v in t2[m].items()})
