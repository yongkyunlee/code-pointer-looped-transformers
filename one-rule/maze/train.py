"""Global attention on cell tokens with a learned relative bias along each axis."""
import argparse
import copy
import hashlib
import json
import math
import time
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from data import batch


class GridBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.heads = 4
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3)
        self.out = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))
        # Soft spatial prior, with a learnable bias for each axis, offset and head.
        offsets = torch.arange(-8, 9).float()
        self.row_bias = nn.Parameter(-offsets.abs().repeat(4, 1))
        self.col_bias = nn.Parameter(-offsets.abs().repeat(4, 1))

    def forward(self, state, rel):
        B, H, W, D = state.shape
        tokens = state.reshape(B, H * W, D)
        q, k, v = self.qkv(self.norm1(tokens)).reshape(B, H*W, 3, 4, D//4).permute(2,0,3,1,4).unbind()
        bias = self.row_bias[:, rel[0]] + self.col_bias[:, rel[1]]
        att = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))
        ans = tokens + self.out(att.transpose(1,2).reshape(B,H*W,D))
        return (ans + self.ff(self.norm2(ans))).reshape(B,H,W,D)


class Net(nn.Module):
    def __init__(self, kind, width):
        super().__init__()
        self.kind = kind
        self.depth = 32 if kind == 'deep' else 8
        if kind == 'narrow':
            width //= 2
        self.embed = nn.Embedding(4, width)
        pair = [GridBlock(width), GridBlock(width)]
        self.blocks = nn.ModuleList([copy.deepcopy(pair[i%2]) for i in range(2 if kind=='tied' else self.depth)])
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width,1))
        self.rel = {}

    def read(self, h):
        return self.head(h).squeeze(-1)

    def step(self, h, x, i, block_index=None):
        n = x.shape[1]
        if n not in self.rel:
            pos = torch.arange(n*n, device=x.device)
            self.rel[n] = tuple((a[:,None]-a).clamp(-8,8)+8 for a in (pos//n, pos%n))
        idx = i%2 if self.kind=='tied' else (i if block_index is None else block_index)
        return self.blocks[idx](h+x if i and i%2==0 else h, self.rel[n])

    def forward(self, grid):
        h = x = self.embed(grid)
        for i in range(self.depth):
            h = self.step(h, x, i)
        return self.read(h)


def load_model(path, device):
    c = torch.load(path, map_location='cpu', weights_only=True)
    model = Net(c['kind'], c['width'])
    model.load_state_dict(c['state'])
    return model.to(device).eval()


def main():
    parser = argparse.ArgumentParser()
    for arg, default in [('steps',1200),('batch-size',32),('seed',1729),('width',48)]:
        parser.add_argument('--'+arg, type=int, default=default)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--kind',choices=['tied','untied','narrow','deep'],required=True)
    a=parser.parse_args()
    torch.manual_seed(a.seed)
    m=Net(a.kind,a.width).to(a.device)
    opt=torch.optim.AdamW(m.parameters(),lr=.001)
    amp=a.device=='cuda'
    scaler=torch.amp.GradScaler('cuda',enabled=amp)
    stream=hashlib.sha256()
    log=[]
    tic=time.monotonic()
    for i in range(a.steps):
        g,y=batch(9,'train',i*a.batch_size,a.batch_size,seed=a.seed)
        stream.update(g.tobytes())
        x=torch.as_tensor(g,device=a.device)
        y=torch.as_tensor(y,device=a.device).float()
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=a.device,dtype=torch.float16,enabled=amp):
            z=m(x)
            loss=F.binary_cross_entropy_with_logits(z.float(),y,pos_weight=y.new_tensor(3.))
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(m.parameters(),1.)
        scaler.step(opt)
        scaler.update()
        lr=.0001+.0009*(1+math.cos(math.pi*(i+1)/a.steps))/2
        for group in opt.param_groups: group['lr']=lr
        if (i+1)%200==0 or i+1==a.steps:
            g,y=batch(9,'validation',0,64)
            with torch.no_grad():
                p=m(torch.as_tensor(g,device=a.device))>=0
                rate=(p==torch.as_tensor(y,device=a.device)).flatten(1).all(1).float().mean().item()
            r=dict(step=i+1,exact=rate,loss=float(loss),elapsed=time.monotonic()-tic)
            log.append(r)
            print(a.kind,r,flush=True)
    torch.save(dict(kind=a.kind,width=a.width,state=m.state_dict()),a.out)
    a.out.with_suffix('.json').write_text(json.dumps(dict(log=log,seed=a.seed,kind=a.kind,
        stream_hash=stream.hexdigest(),params=sum(p.numel() for p in m.parameters())),indent=2))
if __name__=='__main__': main()
