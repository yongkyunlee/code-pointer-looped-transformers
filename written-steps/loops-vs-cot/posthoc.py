"""Post-hoc (not preregistered): a prompt-only baseline for the T3 probes, and probe accuracy by chain length.

Values are confined to 0..9, so the prompt's operations alone narrow down most targets (after '+7' the result is
7, 8 or 9). The baseline is the same logistic-regression probe fitted on one-hot prompt features instead of a
hidden state: the start value, each operation counted from the end (sign x digit) and k. A hidden-state probe
that beats it reads something the prompt's surface does not give linearly.
Writes surface_baseline.json and probe_by_k.json.
"""
import json
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "config.json").read_text())
src = (HERE / "analyze.py").read_text()
ns = {"torch": torch}
exec(src[src.index("def probe("):src.index("t3 = {}")], ns)  # same probe as analyze.py


def fit_predict(xtr, ytr, xte, wd=1e-3):
    torch.manual_seed(0)
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
    xtr, xte = (xtr - mu) / sd, (xte - mu) / sd
    W = torch.zeros(xtr.shape[1], 10, requires_grad=True)
    b = torch.zeros(10, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(xtr @ W + b, ytr) + wd * W.pow(2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return (xte @ W + b).argmax(-1)


def features(r):
    v = torch.zeros(10 + 4 * 18 + 3)
    v[r["values"][0]] = 1
    for j, (s, d) in enumerate(reversed(r["ops"])):
        v[10 + 18 * j + (0 if s == "+" else 9) + d - 1] = 1
    v[10 + 72 + r["k"] - 2] = 1
    return v


TARGETS = {"start a": lambda r: r["values"][0], "first step b": lambda r: r["values"][1],
           "input to last step": lambda r: r["values"][r["k"] - 1], "final answer": lambda r: r["values"][r["k"]]}
DEPTHS = {"ouro": [1, 2, 4, 8], "llama4": [1, 4, 16], "regular": [8, 12, 16]}

baseline, by_k = {}, {}
for m in ["ouro", "llama4", "regular"]:
    rows = json.loads((HERE / "raw" / m / "t3.json").read_text())["rows"]
    X = torch.load(HERE / "raw" / m / "t3_states.pt")["states"].float()
    tr, te = [], []
    for k in CFG["t3"]["ks"]:
        idx = [i for i, r in enumerate(rows) if r["k"] == k]
        cut = int(0.75 * len(idx))
        tr += idx[:cut]
        te += idx[cut:]
    tr, te = torch.tensor(tr), torch.tensor(te)
    F = torch.stack([features(r) for r in rows])
    kte = torch.tensor([rows[i]["k"] for i in te.tolist()])
    by_k[m] = {}
    for name, f in TARGETS.items():
        y = torch.tensor([f(r) for r in rows])
        sp = fit_predict(F[tr], y[tr], F[te])
        if m == "ouro":  # same items and split in every model
            baseline[name] = {"pooled": (sp == y[te]).float().mean().item(),
                              "by_k": {k: ((sp == y[te]) & (kte == k)).sum().item() / (kte == k).sum().item()
                                       for k in CFG["t3"]["ks"]}}
        line = {}
        for d in DEPTHS[m]:
            p = fit_predict(X[tr, d - 1], y[tr], X[te, d - 1])
            line[d] = {k: ((p == y[te]) & (kte == k)).sum().item() / (kte == k).sum().item() for k in CFG["t3"]["ks"]}
        by_k[m][name] = line
        print(m, name, {d: {k: round(a, 2) for k, a in v.items()} for d, v in line.items()}, flush=True)
by_k["prompt_only"] = baseline
(HERE / "surface_baseline.json").write_text(json.dumps(baseline, indent=1))
(HERE / "probe_by_k.json").write_text(json.dumps(by_k, indent=1))
print(json.dumps(baseline, indent=1))
