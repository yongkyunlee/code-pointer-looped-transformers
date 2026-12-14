# E5-E6 loop-moe-rules: rule tables in experts, and router designs past the trained depth. Kaggle GPU T4 x2.
import json, os, subprocess, sys, tempfile, time
from pathlib import Path
T = Path('/kaggle/temp'); T.mkdir(exist_ok=True)
W = Path(tempfile.mkdtemp(dir=T, prefix='e5-'))
OUT = Path('/kaggle/working')
WORKER = r'''
import json, math, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import normalized_mutual_info_score as nmi

D, H, E, TOP, FH, LR = 64, 4, 16, 2, 64, 1e-3
STEPS = {"life": 4000, "add": 3000}
ARMS = ("dense", "shared", "per-loop", "loop-index", "input")
SEEDS = (1, 2, 3, 4)
CFG = {"life": dict(loops=8, batch=64), "add": dict(loops=13, bits=12, batch=128)}
NEIGHBORS = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]
dev = "cuda"


def life_step(b):
    n = sum(np.roll(b, s, axis=(-2, -1)) for s in NEIGHBORS)
    return ((n == 3) | ((b == 1) & (n == 2))).astype(np.int64)


def life_data(rng, count, loops):
    b = (rng.random((count, 16, 16)) < 0.3).astype(np.int64)
    gens = [b]
    for _ in range(loops):
        gens.append(life_step(gens[-1]))
    return np.stack(gens, 1)  # [count, loops+1, 16, 16]


def add_data(rng, count, bits, loops):
    a = rng.integers(0, 2, (count, bits + 1)); b = rng.integers(0, 2, (count, bits + 1))
    a[:, -1] = 0; b[:, -1] = 0
    g, p = a & b, a ^ b
    c = np.zeros_like(a); outs = [p ^ c]; carries = [c]
    for _ in range(loops):
        nc = np.zeros_like(c)
        nc[:, 1:] = g[:, :-1] | (p[:, :-1] & c[:, :-1])
        c = nc; outs.append(p ^ c); carries.append(c)
    return a * 2 + b, np.stack(outs, 1), np.stack(carries, 1), g, p


def neighbors(task, n):
    if task == "life":
        idx = np.arange(256).reshape(16, 16)
        return torch.tensor(np.stack([np.roll(idx, (-dy, -dx), (0, 1)).ravel() for dy, dx in NEIGHBORS], 1), device=dev)
    left = np.arange(n) - 1; left[0] = n  # n is the null slot
    return torch.tensor(np.stack([np.arange(n), left], 1), device=dev)


def sinusoid(t):
    i = torch.arange(D // 2, device=dev).float()
    f = torch.exp(-math.log(10000.0) * 2 * i / D)
    return torch.cat([torch.sin(t * f), torch.cos(t * f)])


class Attn(nn.Module):
    def __init__(self, slots):
        super().__init__()
        self.qkv, self.out = nn.Linear(D, 3 * D), nn.Linear(D, D)
        self.null = nn.Parameter(torch.zeros(2, H, D // H))
        self.slot = nn.Parameter(torch.randn(2, slots, H, D // H) * 0.02)

    def forward(self, h, nb):
        B, N, _ = h.shape
        q, k, v = self.qkv(h).view(B, N, 3, H, D // H).unbind(2)
        k = torch.cat([k, self.null[0].expand(B, 1, H, D // H)], 1)[:, nb] + self.slot[0]
        v = torch.cat([v, self.null[1].expand(B, 1, H, D // H)], 1)[:, nb] + self.slot[1]
        w = ((q.unsqueeze(2) * k).sum(-1) / math.sqrt(D // H)).softmax(2)
        return self.out((w.unsqueeze(-1) * v).sum(2).reshape(B, N, D))


class FF(nn.Module):
    def __init__(self, arm, loops):
        super().__init__()
        self.arm = arm
        if arm == "dense":
            self.net = nn.Sequential(nn.Linear(D, TOP * FH), nn.GELU(), nn.Linear(TOP * FH, D))
            return
        self.up = nn.Parameter(torch.randn(E, D, FH) * D ** -0.5)
        self.down = nn.Parameter(torch.randn(E, FH, D) * FH ** -0.5)
        self.routers = nn.ModuleList(nn.Linear(D, E, bias=False) for _ in range(loops if arm == "per-loop" else 1))
        if arm == "input":
            self.inp = nn.Linear(D, E, bias=False)

    def forward(self, x, t, emb, log):
        if self.arm == "dense":
            return self.net(x), x.new_zeros(())
        z = x + sinusoid(float(t)) if self.arm == "loop-index" else x
        logits = self.routers[min(t, len(self.routers)) - 1](z)
        if self.arm == "input":
            logits = logits + self.inp(emb)
        p = logits.float().softmax(-1)
        val, ids = p.topk(TOP, -1)
        w = val / val.sum(-1, keepdim=True)
        hid = F.gelu(torch.einsum("bnd,edf->bnef", x, self.up))
        out = torch.einsum("bnef,efd->bned", hid, self.down)
        y = (out.gather(2, ids[..., None].expand(*ids.shape, D)) * w[..., None]).sum(2)
        frac = F.one_hot(ids[..., 0], E).float().mean((0, 1))
        if log is not None:
            log.append(ids[..., 0].detach())
        return y, E * (frac * p.mean((0, 1))).sum()


class Net(nn.Module):
    def __init__(self, task, arm):
        super().__init__()
        loops = CFG[task]["loops"]
        self.embed = nn.Embedding(2 if task == "life" else 4, D)
        self.attn = nn.ModuleList(Attn(8 if task == "life" else 2) for _ in range(2))
        self.ff = nn.ModuleList(FF(arm, loops) for _ in range(2))
        self.n1 = nn.ModuleList(nn.LayerNorm(D) for _ in range(2))
        self.n2 = nn.ModuleList(nn.LayerNorm(D) for _ in range(2))
        self.state_norm, self.head = nn.LayerNorm(D), nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 1))

    def forward(self, x, loops, nb, log=None):
        h = emb = self.embed(x)
        outs, bal = [], []
        for t in range(1, loops + 1):
            for i in range(2):
                h = h + self.attn[i](self.n1[i](h), nb)
                y, b = self.ff[i](self.n2[i](h), t, emb, log)
                h = h + y
                bal.append(b)
            h = self.state_norm(h)
            outs.append(self.head(h).squeeze(-1))
        return torch.stack(outs, 1), torch.stack(bal).mean()


def batch(task, rng, n, bits=None):
    c = CFG[task]
    if task == "life":
        g = life_data(rng, n, c["loops"])
        return torch.tensor(g[:, 0].reshape(n, -1), device=dev), torch.tensor(g[:, 1:].reshape(n, c["loops"], -1), device=dev).float()
    x, outs, *_ = add_data(rng, n, bits or c["bits"], c["loops"])
    return torch.tensor(x, device=dev), torch.tensor(outs[:, 1:], device=dev).float()


def train(task, arm, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(1000 * seed + (1 if task == "life" else 2))
    net = Net(task, arm).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.01)
    nb = neighbors(task, CFG[task].get("bits", 0) + 1)
    loops = CFG[task]["loops"]
    steps = STEPS[task]
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = LR * (0.1 + 0.9 * (1 + math.cos(math.pi * step / (steps - 1))) / 2)
        x, y = batch(task, rng, CFG[task]["batch"])
        logits, bal = net(x, loops, nb)
        loss = F.binary_cross_entropy_with_logits(logits, y) + 0.01 * bal
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
    return net.eval(), float(loss.detach())


@torch.no_grad()
def evaluate(task, net):
    rng = np.random.default_rng(424242)
    if task == "life":
        g = life_data(rng, 512, 64)
        x = torch.tensor(g[:, 0].reshape(512, -1), device=dev)
        pred = (net(x, 64, neighbors("life", 0))[0] > 0).cpu().numpy()
        truth = g[:, 1:].reshape(512, 64, -1)
        return {"by_loop": (pred == truth).all(-1).mean(0).round(4).tolist()}
    res = {}
    for bits in (12, 24, 48, 96, 192):
        x, outs, *_ = add_data(rng, 512, bits, bits + 1)
        pred = (net(torch.tensor(x, device=dev), bits + 1, neighbors("add", bits + 1))[0][:, -1] > 0).cpu().numpy()
        res[bits] = round(float((pred == outs[:, -1]).all(-1).mean()), 4)
    return {"by_bits": res}


@torch.no_grad()
def rule_table(task, net):
    """Top-1 expert per token, block and loop against the rule case and the loop number."""
    rng = np.random.default_rng(777)
    log = []
    if task == "life":
        loops = 8
        g = life_data(rng, 64, loops)
        net(torch.tensor(g[:, 0].reshape(64, -1), device=dev), loops, neighbors("life", 0), log)
        prev = g[:, :loops].reshape(64, loops, -1)
        count = sum(np.roll(g[:, :loops], s, axis=(-2, -1)) for s in NEIGHBORS).reshape(64, loops, -1)
        case = prev * 9 + count  # [64, loops, 256]
    else:
        loops, bits = 13, 12
        x, outs, carries, gg, pp = add_data(rng, 128, bits, loops)
        net(torch.tensor(x, device=dev), loops, neighbors("add", bits + 1), log)
        ltype = np.zeros_like(x)
        ltype[:, 1:] = 1 + (gg[:, :-1] * 2 + pp[:, :-1])  # 1 kill, 2 mixed, 3 generate; 0 none
        lcarry = np.zeros((128, loops, bits + 1), dtype=np.int64)
        lcarry[:, :, 1:] = carries[:, :loops, :-1]
        case = (ltype[:, None] * 2 + lcarry) * 2 + pp[:, None]
    case = case.reshape(-1)
    loop_id = np.broadcast_to(np.arange(loops)[None, :, None], (len(log[0]), loops, log[0].shape[1])).reshape(-1)
    result = []
    for blk in range(2):
        ids = torch.stack(log[blk::2], 1).cpu().numpy().reshape(-1)  # [batch, loops, tokens]
        table = np.zeros((int(case.max()) + 1, E), dtype=np.int64)
        np.add.at(table, (case, ids), 1)
        result.append(dict(nmi_case=round(float(nmi(case, ids)), 4), nmi_loop=round(float(nmi(loop_id, ids)), 4),
                           table=table.tolist()))
    return result


if __name__ == "__main__":
    task, out = sys.argv[1], sys.argv[2]
    rows = []
    for seed in SEEDS:
        for arm in ARMS:
            t0 = time.time()
            net, loss = train(task, arm, seed)
            row = dict(task=task, arm=arm, seed=seed, loss=loss, seconds=round(time.time() - t0), **evaluate(task, net))
            if arm == "shared":
                row["rules"] = rule_table(task, net)
            rows.append(row)
            print(task, arm, seed, round(loss, 5), row.get("by_loop", row.get("by_bits")) if task == "add" else row["by_loop"][7:9],
                  row["seconds"], "s", flush=True)
            with open(out, "w") as f:
                json.dump(rows, f)
'''
(W / 'worker.py').write_text(WORKER)
t0 = time.time()
jobs = {}
for card, task in enumerate(('life', 'add')):
    log = open(W / f'{task}.log', 'w')
    jobs[task] = (subprocess.Popen([sys.executable, '-u', str(W / 'worker.py'), task, str(OUT / f'e5-{task}.json')],
                                   env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(card)), stdout=log, stderr=subprocess.STDOUT), log)
while any(p.poll() is None for p, _ in jobs.values()):
    time.sleep(60)
    for task in jobs:
        lines = (W / f'{task}.log').read_text().splitlines()
        print(task, round(time.time() - t0), lines[-1] if lines else '', flush=True)
for task, (p, log) in jobs.items():
    log.close()
    print('====', task, 'exit', p.returncode, flush=True)
    print('\n'.join((W / f'{task}.log').read_text().splitlines()[-30:]), flush=True)
print('E5_DONE', round(time.time() - t0), 's', flush=True)
