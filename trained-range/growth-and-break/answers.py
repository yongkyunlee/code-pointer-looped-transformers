"""Greedy eight-token completions. Check a proposed suffix in a causal forward.

Only the argmax after an already verified prefix is accepted. Across depths that
share a proposed prefix, run the recurrent core once and read each required exit.
"""
from collections import defaultdict
import json

import torch

from clozes import classify


def eos_ids(ad):
    config=getattr(ad.m, "generation_config", None)
    values=getattr(config, "eos_token_id", None)
    return {ad.tok.eos_token_id, *(values if isinstance(values,(list,tuple)) else [values])}


def truncate(ad, tokens, eos):
    generated=[]
    text=""
    for token in tokens:
        generated.append(token)
        if token in eos:
            return generated,text,"eos"
        text=ad.tok.decode(generated,skip_special_tokens=False,clean_up_tokenization_spaces=False)
        if "\n" in text:
            return generated,text.partition("\n")[0],"newline"
    return generated,text,"limit"


def completions(ad, seqs, depths, initial, batch):
    eos=eos_ids(ad)
    pending={(i,d):(initial[i]+[0]*8)[:8] for i in range(len(seqs)) for d in depths}
    result={}
    for iteration in range(8):
        groups=defaultdict(list)
        for (i,d), proposed in pending.items():
            groups[i,tuple(proposed[:7])].append(d)
        keys=sorted(groups,key=lambda key:(max(groups[key]),len(seqs[key[0]])))
        next_pending={}
        for start in range(0,len(keys),batch):
            items=keys[start:start+batch]
            c=ad.context([seqs[i]+list(tail) for i,tail in items])
            h=c.initial
            scheduled=defaultdict(list)
            for j,key in enumerate(items):
                for d in groups[key]:
                    scheduled[d].append((j,key[0]))
            for d in range(1,max(scheduled)+1):
                h=ad.step(h,c,d)
                if d not in scheduled:
                    continue
                # Select eight predecessor positions, starting at the final prompt token.
                rows=torch.tensor([j for j,i in scheduled[d]],device=h.device)
                offsets=torch.tensor([len(seqs[i])-1 for j,i in scheduled[d]],device=h.device)
                positions=(rows[:,None],offsets[:,None]+torch.arange(8,device=h.device))
                logits=ad.logits(h,c,positions)
                if not torch.isfinite(logits).all().item():
                    raise FloatingPointError(f"Nonfinite generation logits at depth {d}")
                predictions=logits.argmax(-1).tolist()
                for (_,i), predicted in zip(scheduled[d],predictions,strict=True):
                    proposed=pending[i,d]
                    # Up to and including the first disagreement, every predecessor
                    # token matches. Positions past that disagreement need another pass.
                    limit=next((k+1 for k in range(7) if predicted[k]!=proposed[k]),8)
                    tokens,text,stop=truncate(ad,predicted[:limit],eos)
                    if stop!="limit" or limit==8:
                        result[i,d]=(tokens,text,stop)
                    else:
                        next_pending[i,d]=predicted
        pending=next_pending
        if not pending:
            return result
    raise AssertionError("Causal greedy verification should settle within eight sweeps")


def measure_answers(ad, bank, seqs, horizon, out, batch):
    from worker import save
    native=ad.native_depth
    baseline=None
    previous=[[] for _ in bank]
    width = 32 if native >= 16 else 8
    blocks=[[native]]+[list(range(lo,min(horizon+1,lo+width))) for lo in range(native+1,horizon+1,width)]
    for block in blocks:
        missing=[d for d in block if not (out/"answers"/f"d{d:02d}.json").exists()]
        if missing:
            solved=completions(ad,seqs,missing,previous,batch)
        for d in block:
            path=out/"answers"/f"d{d:02d}.json"
            if not path.exists():
                rows=[]
                for i,p in enumerate(bank):
                    tokens,text,stop=solved[i,d]
                    label,_=classify(p["id"],text)
                    rows.append(dict(id=p["id"],depth=d,tokens=tokens,text=text,stop=stop,label=label))
                save(path,rows)
            rows=json.loads(path.read_text())
            previous=[r["tokens"] for r in rows]
            correct={r["id"] for r in rows if r["label"]=="correct"}
            if d==native:
                baseline=correct
            print(ad.name,"depth",d,"correct",len(correct),"retained",len(baseline & correct),"/",len(baseline),flush=True)
            if not baseline or (d>native and 2*len(baseline & correct)<=len(baseline)):
                return
