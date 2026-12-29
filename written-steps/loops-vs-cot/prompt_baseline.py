"""Prompt-only probe with its settings chosen by cross-validation (not preregistered).

posthoc.py fits the prompt-only probe with the hidden-state probes' weight penalty, which is too strong for so few
features. This script picks the penalty, and whether operations are counted from the start or the end of the chain,
by five-fold cross-validation on the training chains. Copies of one chain stay in one fold. The split is the one in
analyze.py. Accuracy is also given without the test chains that repeat a training chain.
Usage: python prompt_baseline.py   (reads raw/ouro/t3.json, writes prompt_baseline.json)
"""
import json
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
PENALTIES = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7]
TARGETS = {"first step b": lambda r: r["values"][1], "input to last step": lambda r: r["values"][r["k"] - 1],
           "final answer": lambda r: r["values"][r["k"]]}


def features(r, order):
    v = torch.zeros(10 + 4 * 18 + 3, dtype=torch.float64)
    v[r["values"][0]] = 1
    for j, (s, d) in enumerate(r["ops"] if order == "start" else reversed(r["ops"])):
        v[10 + 18 * j + (0 if s == "+" else 9) + d - 1] = 1
    v[10 + 72 + r["k"] - 2] = 1
    return v


def hits(X, y, fit, score, wd):
    """The probe of analyze.py, run to convergence. True where the prediction on `score` is right."""
    mu, sd = X[fit].mean(0), X[fit].std(0) + 1e-6
    a, b = (X[fit] - mu) / sd, (X[score] - mu) / sd
    W = torch.zeros(X.shape[1], 10, dtype=torch.float64, requires_grad=True)
    c = torch.zeros(10, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([W, c], max_iter=3000, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(a @ W + c, y[fit]) + wd * W.pow(2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return (b @ W + c).argmax(-1) == y[score]


def main():
    ks = json.loads((HERE / "config.json").read_text())["t3"]["ks"]
    rows = json.loads((HERE / "raw" / "ouro" / "t3.json").read_text())["rows"]  # same items in every model
    train, test = [], []
    for k in ks:
        idx = [i for i, r in enumerate(rows) if r["k"] == k]
        cut = int(0.75 * len(idx))
        train += idx[:cut]
        test += idx[cut:]
    chain = [json.dumps([r["values"][0], r["ops"]]) for r in rows]
    unique = list(dict.fromkeys(chain[i] for i in train))
    fold = {c: j % 5 for j, c in enumerate(unique)}
    folds = [([i for i in train if fold[chain[i]] != f], [i for i in train if fold[chain[i]] == f]) for f in range(5)]
    new = torch.tensor([chain[i] not in fold for i in test])
    X = {order: torch.stack([features(r, order) for r in rows]) for order in ("start", "end")}
    out = {"test_chains": len(test), "repeated_in_training": int((~new).sum())}
    for name, value in TARGETS.items():
        y = torch.tensor([value(r) for r in rows])
        cv = {(order, wd): sum(hits(X[order], y, a, b, wd).sum().item() for a, b in folds) / len(train)
              for order in X for wd in PENALTIES}
        order, wd = max(cv, key=cv.get)
        right = hits(X[order], y, train, test, wd)
        out[name] = {"operations_counted_from": order, "penalty": wd, "cv_accuracy": cv[order, wd],
                     "test_accuracy": right.double().mean().item(),
                     "test_accuracy_without_repeats": right[new].double().mean().item()}
        print(name, out[name], flush=True)
    (HERE / "prompt_baseline.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
