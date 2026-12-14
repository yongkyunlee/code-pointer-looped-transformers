"""Branch clean trajectories at loop boundaries; each saved shard is independently resumable."""
from collections import defaultdict
from pathlib import Path
import json
import torch
from gates import PAIRS,PROMPTS,buckets,save
from prepare import stable_seed

SWAPS=(2,4,8,16,32)
WIPES=(4,8,16)

def load(p):
    return json.loads(p.read_text())

class Trace:
    def __init__(self):
        self.top=[]
        self.finite=[]
        self.prob=[]
    def add(self,logits,show=None):
        self.top.append(logits.argmax(-1))
        self.finite.append(torch.isfinite(logits).all())
        if show is not None:
            index,gold=show
            self.prob.append(logits[index].softmax(-1)[gold])
    def finish(self):
        finite=torch.stack(self.finite)
        if not finite.all().item():
            offsets=(~finite).nonzero().flatten().tolist()
            raise FloatingPointError(f"Nonfinite full-vocabulary trajectory at offsets {offsets}")
        return torch.stack(self.top,1).tolist(),torch.stack(self.prob).tolist() if self.prob else None

def follow(ad,c,h,begin,end,show=None,snap=(),boundary=True):
    states={begin:h} if begin in snap else {}
    trace=Trace()
    if boundary:trace.add(ad.read(h,c),show)
    for d in range(begin+1,end+1):
        h=ad.step(h,c,d)
        if d in snap:states[d]=h
        trace.add(ad.read(h,c),show)
    ids,prob=trace.finish()
    return states,ids,prob

def p1(ad,out,batch):
    screen=load(out/"p1-screen.json")
    sides=defaultdict(dict)
    for v in screen:sides[v["id"]][v["side"]]=v
    key=str(ad.depth)
    eligible=[]
    for p in PAIRS:
        row=sides[p["id"]]
        if all(row[k]["top"][key]==row[k]["gold"] for k in ("old","new")):
            eligible.append(dict(p,ids=row["old"]["ids"],side=row))
    for part in buckets(eligible,batch):
        dest=out/("p1-"+part[0]["id"]+".json")
        if dest.exists():continue
        ctx={k:ad.context([p["side"][k]["ids"] for p in part]) for k in ("old","new","control")}
        seeds=[p["seed"] for p in part]
        h0=ad.initial(ctx["old"],seeds)
        show=None
        for i,p in enumerate(part):
            if p["id"]=="capital-000":
                show=i,[p["side"][k]["gold"] for k in ("old","new")]
        states,old_top,old_prob=follow(ad,ctx["old"],h0,0,64,show,SWAPS)
        h_new=ad.initial(ctx["new"],seeds)
        _,new_top,_=follow(ad,ctx["new"],h_new,0,64)
        _,zero_top,_=follow(ad,ctx["new"],h0,0,64)
        if zero_top!=new_top:raise AssertionError("loop-zero swap mismatch")
        result=[dict(id=p["id"],old_clean=a,new_clean=b,zero=c,swaps={}) for p,a,b,c in zip(part,old_top,new_top,zero_top)]
        # Build a second old input from its IDs for the identical-prompt control.
        ctx["identical"]=ad.context([p["ids"] for p in part])
        for r in SWAPS:
            for label in ("new","control","identical"):
                display=show if r==8 and label=="new" else None
                _,top,prob=follow(ad,ctx[label],states[r],r,64,display)
                for i,(row,curve) in enumerate(zip(result,top)):
                    if label=="identical" and curve!=row["old_clean"][r:]:
                        raise AssertionError("Identical swap differs from clean")
                    interval=row["swaps"].setdefault(str(r),{})
                    interval[label]=curve
                    if display is not None and i==display[0]:
                        row["paris_tokyo"]=old_prob[:r+1]+prob[1:]
        save(dest,result)
        print("P1",dest.name,len(result),flush=True)

def clean_bank(ad,parts,depths,until):
    """Keep only three boundary snapshots per recipient and donor, on host."""
    bank={}
    for part in parts:
        c=ad.context([p["ids"] for p in part])
        h=ad.initial(c,[p["seed"] for p in part])
        # The initial state on Raven/Parcae has no answer interpretation, but the lens is defined.
        states,top,_=follow(ad,c,h,0,until,snap=(0,*depths))
        states={d:v.cpu() for d,v in states.items()}
        for i,(p,curve) in enumerate(zip(part,top)):
            bank[p["id"]]=dict(top=curve,states={d:v[i].clone() for d,v in states.items()})
    return bank

def p2(ad,out,batch):
    screen=load(out/"p2-screen.json")
    panel=screen["selected"]
    if len(panel)!=300:
        print("P2 stopped at eligibility",len(panel),flush=True)
        return
    docs={p["id"]:p for p in PROMPTS}
    tested={p["id"]:p for p in screen["tested"]}
    lengths=defaultdict(list)
    for pid in panel:lengths[len(tested[pid]["ids"])].append(pid)
    depths=(8,) if ad.name=="regular" else WIPES
    horizon=8 if ad.name=="regular" else 24
    for length,members in lengths.items():
        dest=out/f"p2-len-{length}.json"
        if dest.exists():continue
        jobs=[dict(id=pid,ids=tested[pid]["ids"],seed=docs[pid]["seed"]) for pid in members]
        donor_ids=sorted({tested[pid]["donor"] for pid in members})
        donors=[dict(id=pid,ids=ad.ids(docs[pid]["text"]),seed=docs[pid]["seed"]) for pid in donor_ids]
        assert all(len(p["ids"])==length for p in jobs+donors)
        bank=clean_bank(ad,buckets(jobs,batch),depths,max(depths)+horizon)
        # Readouts are unnecessary for donors. Only same-depth residuals are used.
        donor_states={}
        for group in buckets(donors,batch):
            c=ad.context([p["ids"] for p in group])
            h=ad.initial(c,[p["seed"] for p in group])
            for d in range(1,max(depths)+1):
                h=ad.step(h,c,d)
                if d in depths:
                    snapshot=h.cpu()
                    for i,p in enumerate(group):donor_states[p["id"],d]=snapshot[i].clone()
        results={pid:dict(id=pid,donor=tested[pid]["donor"],clean=bank[pid]["top"],wipes={}) for pid in members}
        for d in depths:
            conditions=[]
            for p in jobs:
                pid=p["id"]
                current=bank[pid]["states"][d]
                seed=stable_seed(f"noise/{ad.name}/{pid}/{d}")
                g=torch.Generator(device="cpu").manual_seed(seed)
                noise=torch.randn(current.shape,generator=g,dtype=torch.float32)
                noise=noise*(current.float().norm(dim=-1,keepdim=True)/noise.norm(dim=-1,keepdim=True))
                alternatives=dict(donor=donor_states[tested[pid]["donor"],d],noise=noise.to(current.dtype),initial=bank[pid]["states"][0])
                results[pid]["wipes"][str(d)]={"noise_seed":seed}
                for kind,value in alternatives.items():
                    for mask in ("last","all"):
                        h=value
                        if mask=="last":
                            h=current.clone()
                            h[-1]=value[-1]
                        conditions.append((pid,p["ids"],kind+"_"+mask,h))
            for start in range(0,len(conditions),batch):
                group=conditions[start:start+batch]
                c=ad.context([row[1] for row in group])
                h=torch.stack([row[3] for row in group]).to("mps")
                _,top,_=follow(ad,c,h,d,d+horizon)
                for (pid,_,condition,_),curve in zip(group,top):
                    results[pid]["wipes"][str(d)][condition]=curve
        save(dest,list(results.values()))
        print("P2 length",length,"prompts",len(members),flush=True)

def measure(ad,out,batch):
    gate=load(out/"parity.json")
    if not gate.get("controls_pass") or not gate["native_pass"]:
        print("Stopped at adapter gate",flush=True)
        return
    if ad.raven or ad.name=="parcae":p1(ad,out,batch)
    p2(ad,out,batch)
