"""Look inside the P1 tracing models loop by loop. Views are defined in PREREGISTRATION.md.

Usage: python analyze.py            (reads weights/*.pt, writes summary.json)
"""
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "practical-tracing"))
import tracing as T  # noqa: E402

torch.set_num_threads(4)
torch.manual_seed(0)
PROBE_PROGRAMS = 1024
STEPS_LONG = 16


# ------------------------------------------------------------------ instrumented forward
def layer_forward(layer, x):
    y = layer.n1(x)
    a, w = layer.attn(y, y, y, need_weights=True, average_attn_weights=False)
    x = x + a
    x = x + layer.ff(layer.n2(x))
    return layer.out_norm(x), w                                # w: [B, H, L, L]


@torch.no_grad()
def trace(model, d, steps, patch=None):
    """Run with per-loop attention from the query, states and readouts.
    patch = (t, line_index[B], states[steps + 1, B, W]): after loop t (0 = the input), the state of that line
    in each program is replaced by the given one."""
    lhs, rhs, q = (torch.from_numpy(d[k]) for k in ("lhs", "rhs", "q"))
    x = model.start(lhs, rhs, q)
    rows = torch.arange(x.shape[0])
    states, attn, logits = [x.clone()], [], []
    if patch and patch[0] == 0:
        x[rows, patch[1]] = patch[2][0]
    for k in range(1, steps + 1):
        layer = model.layers[min(k, len(model.layers)) - 1]
        x, w = layer_forward(layer, x)
        if patch and patch[0] == k:
            x[rows, patch[1]] = patch[2][k]
        states.append(x.clone())
        attn.append(w[:, :, -1, :-1])                          # query row onto the program lines
        logits.append(model.read(x))
    return dict(states=torch.stack(states), attn=torch.stack(attn, 1), pred=torch.stack(logits, 1).argmax(-1))


# ------------------------------------------------------------------ program structure
def structure(d):
    """For every program: next[name] map, the query chain's line index per hop, and each line's (depth, chain end)."""
    n, L = d["lhs"].shape
    hop_line = []
    depth = np.zeros((n, L), int)
    end = np.zeros((n, L), int)
    for i in range(n):
        nxt = {int(a): int(b) for a, b in zip(d["lhs"][i], d["rhs"][i])}
        where = {int(a): j for j, a in enumerate(d["lhs"][i])}
        node, lines = int(d["q"][i]), []
        while node < T.NAMES:
            lines.append(where[node])
            node = nxt[node]
        hop_line.append(lines)
        for j, a in enumerate(d["lhs"][i]):
            k, node = 0, int(a)
            while node < T.NAMES:
                node, k = nxt[node], k + 1
            depth[i, j], end[i, j] = k, node
    return hop_line, depth, end


def chain_nodes(d, i, start, n):
    """Nodes reached from name `start` after 1..n hops (the digit repeats once reached)."""
    nxt = {int(a): int(b) for a, b in zip(d["lhs"][i], d["rhs"][i])}
    out, node = [], start
    for _ in range(n):
        node = nxt.get(node, node)
        out.append(node)
    return out


# ------------------------------------------------------------------ views
def view_attention(model, h, steps):
    d = T.test_set(h)
    r = trace(model, d, steps)
    hop_line, _, _ = structure(d)
    idx = torch.tensor(hop_line)                               # [n, h]
    a = r["attn"]                                              # [n, steps, H, L]
    on_chain = torch.gather(a, 3, idx[:, None, None, :].expand(-1, a.shape[1], a.shape[2], -1))  # [n, steps, H, h]
    mean = on_chain.mean(0)                                    # [steps, H, h]
    target = [min(k, h) - 1 for k in range(1, steps + 1)]       # hop line due at loop k
    best_head = [int(mean[k, :, target[k]].argmax()) for k in range(steps)]
    grid = torch.stack([mean[k, best_head[k]] for k in range(steps)]).numpy()          # [steps, h]
    other = 1 - on_chain.sum(-1).mean(0)                       # [steps, H]
    return dict(h=h, steps=steps, best_head=best_head, grid=grid.round(4).tolist(),
                on_due_line=[float(grid[k, target[k]]) for k in range(steps)],
                off_chain_best_head=[float(other[k, best_head[k]]) for k in range(steps)],
                head_mean_on_due_line=[float(mean[k, :, target[k]].mean()) for k in range(steps)])


def line_features(model, d, steps):
    r = trace(model, d, steps)
    _, depth, end = structure(d)
    return r["states"][:, :, :-1].numpy(), depth, end           # [steps + 1, n, L, W]


def probe_targets(d, depth, dist):
    """Node `dist` hops down from each line's own left side; -1 where the chain ends earlier than that."""
    n, L = d["lhs"].shape
    out = np.full((n, L), -1)
    for i in range(n):
        for j in range(L):
            if depth[i, j] >= dist:
                out[i, j] = chain_nodes(d, i, int(d["lhs"][i, j]), dist)[-1]
    return out


def fit_probe(x, y, xt, yt):
    x, y, xt, yt = (torch.from_numpy(v) for v in (x, y, xt, yt))
    mu, sd = x.mean(0), x.std(0) + 1e-5
    x, xt = (x - mu) / sd, (xt - mu) / sd
    lin = torch.nn.Linear(x.shape[1], T.VOCAB_OUT)
    opt = torch.optim.Adam(lin.parameters(), lr=0.01, weight_decay=1e-4)
    for _ in range(400):
        loss = F.cross_entropy(lin(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return float((lin(xt).argmax(-1) == yt).float().mean())


def view_probes(model, steps=8, h=8):
    train = T.build_set(555, h, PROBE_PROGRAMS, 3)
    test = T.test_set(h)
    ftr, dtr, _ = line_features(model, train, steps)
    fte, dte, _ = line_features(model, test, steps)
    acc = np.zeros((steps + 1, h))
    for dist in range(1, h + 1):
        ytr, yte = probe_targets(train, dtr, dist), probe_targets(test, dte, dist)
        mtr, mte = ytr >= 0, yte >= 0
        for k in range(steps + 1):
            acc[k, dist - 1] = fit_probe(ftr[k][mtr].astype(np.float32), ytr[mtr], fte[k][mte].astype(np.float32),
                                         yte[mte])
    return dict(h=h, loops=list(range(steps + 1)), distances=list(range(1, h + 1)), acc=acc.round(4).tolist())


def edited_program(d, hop_line, depth, end, j, rng):
    """Point the query chain's hop-j line at the node of another chain with the same depth."""
    e = {k: v.copy() for k, v in d.items()}
    new_digit = np.zeros(len(d["q"]), int)
    for i in range(len(d["q"])):
        line = hop_line[i][j - 1]
        q_end = end[i, line]
        others = sorted({int(c) for c in end[i] if c != q_end})
        c = others[rng.integers(len(others))]
        want = depth[i, line] - 1                               # depth of the node the line now points to
        if want == 0:
            e["rhs"][i, line] = c
        else:
            cand = [jj for jj in range(d["lhs"].shape[1]) if end[i, jj] == c and depth[i, jj] == want]
            e["rhs"][i, line] = d["lhs"][i, cand[0]]
        new_digit[i] = c
    return e, new_digit


def view_patching(model, h=8, steps=8):
    d = T.test_set(h)
    hop_line, depth, end = structure(d)
    base = trace(model, d, steps)
    old_digit = np.array([hl and end[i, hl[0]] for i, hl in enumerate(hop_line)])
    rng = np.random.default_rng(5)
    out = {}
    for j in range(1, h + 1):
        e, new_digit = edited_program(d, hop_line, depth, end, j, rng)
        er = trace(model, e, steps)
        line = torch.tensor([hl[j - 1] for hl in hop_line])
        rows = torch.arange(len(line))
        donor = er["states"][:, rows, line]                    # [steps + 1, n, W]
        full_edit = float((er["pred"][:, -1].numpy() == new_digit).mean())
        follows, keeps = [], []
        for t in range(0, steps + 1):
            p = trace(model, d, steps, patch=(t, line, donor))["pred"][:, -1].numpy()
            follows.append(float((p == new_digit).mean()))
            keeps.append(float((p == old_digit).mean()))
        out[str(j)] = dict(edited_program_follows=full_edit, follows_after_patch_at=follows, keeps_original=keeps,
                           base_correct=float((base["pred"][:, -1].numpy() == old_digit).mean()))
    return out


def view_long(model):
    rows = {}
    for h in range(9, 17):
        d = T.test_set(h)
        r = trace(model, d, STEPS_LONG)
        tgt = T.targets_for(d["path"], STEPS_LONG)
        pred = r["pred"].numpy()
        ok = pred == tgt
        first_off = np.where(ok.all(1), STEPS_LONG + 1, np.argmax(~ok, 1) + 1)
        _, depth, end = structure(d)
        chain_names = [set(int(x) for x in d["path"][i][:-1]) | {int(d["q"][i])} for i in range(len(d["q"]))]
        final = pred[:, -1]
        cats = dict(correct=0, query_chain_name=0, other_name=0, other_digit=0)
        for i, p in enumerate(final):
            if p == tgt[i, -1]:
                cats["correct"] += 1
            elif p >= T.NAMES:
                cats["other_digit"] += 1
            elif p in chain_names[i]:
                cats["query_chain_name"] += 1
            else:
                cats["other_name"] += 1
        rows[str(h)] = dict(per_loop=ok.mean(0).round(4).tolist(),
                            first_off_loop_median=float(np.median(first_off)), final=cats)
    return rows


def main():
    out = {}
    for p in sorted((HERE / "weights").glob("*.pt")):
        seed, size, arm = p.stem.split("-")
        model = T.Tracer(arm)
        model.load_state_dict(torch.load(p))
        model.eval()
        meta = json.loads(p.with_suffix(".json").read_text())
        r = dict(seed=int(seed), size=int(size), arm=arm, hop8=meta["score"]["8"]["exact"],
                 hop16=meta["score"]["16"]["exact"])
        r["attention8"] = view_attention(model, 8, 8)
        r["attention16"] = view_attention(model, 16, STEPS_LONG)
        r["long"] = view_long(model)
        r["probes"] = view_probes(model)
        r["patching"] = view_patching(model)
        out[p.stem] = r
        print(p.stem, "hop8", r["hop8"], "due-line attention", [round(v, 2) for v in r["attention8"]["on_due_line"]],
              flush=True)
    (HERE / "summary.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
