"""Full unpadded Frobenius norms; each tangent follows the clean path."""
import torch


def real_mask(h, lengths):
    return (torch.arange(h.shape[1], device=h.device)[None] <
            torch.tensor(lengths,device=h.device)[:,None])[:,:,None]


def norms(h, mask):
    return torch.linalg.vector_norm(h.masked_fill(~mask, 0), dim=(1,2))


def inject(h, lengths, seeds):
    mask = real_mask(h, lengths)
    noise = torch.zeros(h.shape, dtype=torch.float32)
    for i, (n, seed) in enumerate(zip(lengths, seeds, strict=True)):
        noise[i,:n] = torch.randn((n,h.shape[-1]), generator=torch.Generator().manual_seed(seed))
    noise = noise.to(h.device)
    state = norms(h, mask)
    y = h + noise * (0.001 * state / norms(noise, mask))[:,None,None]
    delta = y - h
    return y, delta, mask, state, norms(delta, mask)


def jvp(fn, h, v):
    try:
        return torch.func.jvp(fn, (h,), (v,))
    except (RuntimeError, NotImplementedError) as exc:
        if not any(s in str(exc).lower() for s in ("forward ad","forward-mode","not implemented","not support","storage")):
            raise
        return torch.autograd.functional.jvp(fn, h, v, create_graph=False, strict=True)


def gate(ad):
    rows = []
    for i, s in enumerate(("The red box holds a pear. It holds a", "Four plus six equals")):
        c = ad.context([ad.encode(s)])
        x = ad.step(c.initial, c, 1)
        y, delta, mask, state, d1 = inject(x, c.lengths, [51900+i])
        fn = lambda h: ad.step(h,c,2)
        clean = fn(x)
        noop = fn(x.clone() + torch.zeros_like(x))
        fd = norms(fn(y)-clean, mask).item()
        _, v = jvp(fn,x,delta/d1[:,None,None])
        linear = norms(v, mask).item() * d1.item()
        h = x
        for depth in range(2,ad.native_depth+1):
            h = ad.step(h, c, depth)
        actual = ad.logits(h,c,(slice(None),-1))
        ref = ad.native(c)
        error = ((actual-ref).norm()/ref.norm()).item()
        row = dict(text=s, ids=c.ids[0].tolist(), ref_top=ref.argmax().item(),
            manual_top=actual.argmax().item(), relative_error=error, noop_max=(clean-noop).abs().max().item(),
            state_norm=state.item(), injected=d1.item(), finite_distance=fd, tangent_distance=linear)
        rows.append(row)
    return rows


def gate_pass(rows):
    import math
    return len(rows)==2 and all(all(math.isfinite(v) for v in
        (r["relative_error"],r["noop_max"],r["state_norm"],r["injected"],r["finite_distance"],r["tangent_distance"]))
        and r["ref_top"]==r["manual_top"] and r["relative_error"]<=0.001 and r["noop_max"]==0
        and r["state_norm"]>0 and abs(r["injected"]/r["state_norm"]-0.001)<=0.00001
        and r["finite_distance"]>0 and r["tangent_distance"]>0
        and abs(r["tangent_distance"]/r["finite_distance"]-1)<=0.10 for r in rows)


def growth(ad, bank, seqs, indices, horizon, tangent):
    c = ad.context([seqs[i] for i in indices])
    clean = ad.step(c.initial,c,1)
    moved, delta, mask, state, d1 = inject(clean,c.lengths,[51000+i for i in indices])
    values = [d1.cpu().tolist()]
    logs = [[0.0]*len(indices)]
    if tangent:
        v = delta / d1[:,None,None]
    for depth in range(2,horizon+1):
        if tangent:
            fn = lambda h: ad.step(h,c,depth)
            clean, v = jvp(fn,clean,v)
            factor = norms(v,mask)
            logs.append(factor.log().cpu().tolist())
            v = (v/factor[:,None,None]).masked_fill(~mask,0)
        else:
            clean = ad.step(clean,c,depth)
            moved = ad.step(moved,c,depth)
            values.append(norms(moved-clean,mask).cpu().tolist())
    return [dict(id=bank[i]["id"], seed=51000+i, state_norm=state[j].item(), injection=d1[j].item(),
                 **({"log_multipliers":[r[j] for r in logs]} if tangent else
                    {"distances":[r[j] for r in values]})) for j,i in enumerate(indices)]
