"""K2b's dense untied Life path at 5b5ca0bc8a35a88c857466bedd0f7935c371657a."""
import copy
import csv
import hashlib
import math
import time

import torch
from torch import nn
import torch.nn.functional as F

from design import digest, dump, packed, schedule
from train import OFFSETS, life_step, weights_hash

WIDTH = 48


class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.dense = nn.Sequential(nn.Linear(WIDTH, 100, bias=False), nn.GELU(),
                                   nn.Linear(100, WIDTH, bias=False))

    def forward(self, state):
        return self.dense(state)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(WIDTH)
        self.norm2 = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH)
        self.out = nn.Linear(WIDTH, WIDTH)
        self.state_norm = nn.LayerNorm(WIDTH)

    def forward(self, tokens, geometry):
        b, n, d = tokens.shape
        q, k, v = self.qkv(self.norm1(tokens)).reshape(b, n, 3, 4, d // 4).permute(2, 0, 3, 1, 4).unbind()
        keys, values = k[:, :, geometry], v[:, :, geometry]
        scores = (q.unsqueeze(-2) * keys).sum(-1) / math.sqrt(d // 4)
        attended = (scores.softmax(-1).unsqueeze(-1) * values).sum(-2)
        state = tokens + self.out(attended.transpose(1, 2).reshape(b, n, d))
        return self.state_norm(state + self.ff(self.norm2(state)))


class DenseLife(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(2, WIDTH)
        self.head = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 1))
        pair = [Block(), Block()]
        for block in pair:
            block.ff = FeedForward()
        self.blocks = nn.ModuleList(copy.deepcopy(pair[i % 2]) for i in range(8))
        self.geometry = {}

    def forward(self, x, exits):
        n = x.shape[1]
        key = x.device, n
        if key not in self.geometry:
            p = torch.arange(n*n, device=x.device)
            self.geometry[key] = torch.stack([p.reshape(n, n).roll((-dy, -dx), (0, 1)).flatten()
                                              for dy, dx in OFFSETS], dim=1)
        state = self.embed(x.flatten(1))
        outputs = {}
        for visit in range(1, max(exits) + 1):
            pair = min(visit, 4) - 1
            for i in range(2*pair, 2*pair+2):
                state = self.blocks[i](state, self.geometry[key])
            if visit in exits:
                outputs[visit] = self.head(state).squeeze(-1).reshape_as(x)
        return outputs


@torch.inference_mode()
def predict_dense(model, boards):
    generations = (4, 8, 32)
    masks = {str(g): [] for g in generations}
    for start in range(0, len(boards), 8):
        xb = torch.from_numpy(boards[start:start+8]).long()
        for g, logits in model(xb, generations).items():
            if logits.dtype != torch.float32 or not torch.isfinite(logits).all():
                raise FloatingPointError("Invalid dense evaluation logits")
            masks[str(g)].extend(packed(b) for b in (logits >= 0).numpy())
    return masks


def fit_dense(job, training, boards, folder, revision):
    seed, size, arm, steps, rate = job
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    model = DenseLife().train()
    params = sum(p.numel() for p in model.parameters())
    assert params == 154609
    initial = weights_hash(model)
    model.cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=.01)
    scaler = torch.amp.GradScaler("cuda", init_scale=128)
    indices, _ = schedule(seed, size, steps)
    inputs = hashlib.sha256()
    skipped = []
    exits = (1, 2, 3, 4)
    with (folder / "steps.csv").open("w", newline="") as log:
        writer = csv.writer(log)
        writer.writerow(("step", "visits", "heads", "lr", "loss", "grad_norm", "skipped"))
        for i, batch in enumerate(indices):
            lr = rate * (.1 + .9 * (1 + math.cos(math.pi*i/(steps-1))) / 2)
            for group in opt.param_groups:
                group["lr"] = lr
            board = training[batch]
            inputs.update(board.tobytes())
            x = torch.as_tensor(board, device="cuda", dtype=torch.long)
            targets = []
            for _ in exits:
                board = life_step(board)
                targets.append(torch.as_tensor(board, device="cuda", dtype=torch.float32))
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(x, exits)
                loss = torch.stack([F.binary_cross_entropy_with_logits(logits[k].float(), targets[k-1])
                                    for k in exits]).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite K2b loss at step {i+1}")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            norm = nn.utils.clip_grad_norm_(model.parameters(), 1.)
            before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            overflow = scaler.get_scale() < before
            if overflow:
                skipped.append(i+1)
            elif not torch.isfinite(norm):
                raise FloatingPointError("Nonfinite K2b gradient norm")
            writer.writerow((i+1, 4, 4, lr, loss.item(), norm.item(), int(overflow)))
            if (i+1) % 100 == 0:
                log.flush()
                print(arm, i+1, loss.item(), flush=True)
            if len(skipped) > .01 * steps:
                raise FloatingPointError("Exceeded K2b overflow allowance")
    model.cpu().eval()
    if any(not torch.isfinite(p).all() for p in model.parameters()):
        raise FloatingPointError("Nonfinite K2b final weights")
    ckpt = folder / "checkpoint.pt"
    torch.save(dict(seed=seed, size=size, arm=arm, source_commit=revision, steps=steps, peak_lr=rate,
                    weights=model.state_dict()), ckpt)
    dump(folder / "train.json", dict(seed=seed, size=size, arm=arm, steps=steps, peak_lr=rate,
         source_commit=revision, params=params, initial_model_sha256=initial,
         bank_sha256=digest(training[:size].tobytes()), index_sha256=digest(indices.tobytes()),
         board_stream_sha256=inputs.hexdigest(), successful_steps=steps-len(skipped), skipped_steps=skipped,
         train_seconds=time.monotonic()-started, block_calls=8*steps,
         checkpoint_sha256=digest(ckpt.read_bytes()), peak_allocated_bytes=torch.cuda.max_memory_allocated()))
    return predict_dense(model, boards)
