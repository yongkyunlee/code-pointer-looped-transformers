"""Native parity, no-op controls and frozen eligibility. One model per process."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import json
import torch
from prepare import BASE,digest,stable_seed

PAIRS=[json.loads(s) for s in (BASE/"pairs.jsonl").read_text().splitlines()]
PROMPTS=[json.loads(s) for s in (BASE/"prompts.jsonl").read_text().splitlines()]
assert sha256((BASE/"pairs.jsonl").read_bytes()).hexdigest()=="b322c50d5efa8ff8bd873721fd92970a7273298e56519b3dac6ced0afb3a5f0b"
assert sha256((BASE/"prompts.jsonl").read_bytes()).hexdigest()=="5451937b0f91a69db4b19659d4bc9adb0dc7a2b536700a189be7af02d738f71a"

def save(path,data):
    path=Path(path)
    temp=path.with_suffix(".partial")
    temp.write_text(json.dumps(data,separators=(",",":"),allow_nan=False)+"\n")
    temp.replace(path)

def buckets(rows,size):
    groups=defaultdict(list)
    for row in rows:groups[len(row["ids"])].append(row)
    for group in groups.values():
        for start in range(0,len(group),size):
            yield group[start:start+size]

def parity(ad):
    def ctx(t):return ad.context([ad.ids(t)])
    sentence="The red box holds a pear. It holds a"
    c=ctx(sentence)
    initial=ad.initial(c,[stable_seed(sentence)])
    native=ad.native(c,initial)
    h=initial
    for d in range(1,ad.depth+1):
        h=ad.step(h,c,d)
    logits=ad.read(h,c)
    delta=(logits-native).abs()
    atol,rtol=(0.001,0.0001) if ad.dtype==torch.float32 else (0.025,0.002)
    report=dict(max_error=delta.max().item(),native_top=native.argmax().item(),manual_top=logits.argmax().item(),
                finite=bool((torch.isfinite(native)&torch.isfinite(logits)).all()),atol=atol,rtol=rtol,
                elements_outside=int((delta>atol+rtol*native.abs()).sum()))
    report["native_pass"]=report["finite"] and report["elements_outside"]==0 and report["native_top"]==report["manual_top"]
    if not report["native_pass"]:return report
    # Independent passes in the same shape; read the branch between updates but leave the reference unread.
    src="The red box holds a pear. It holds a"
    dst="The red box holds a plum. It holds a"
    if len(ad.ids(src))!=len(ad.ids(dst)):dst=src.replace("red","big")
    old,new=ctx(src),ctx(dst)
    assert old.ids.shape==new.ids.shape and not torch.equal(old.ids,new.ids)
    seed=stable_seed(src)
    h=ad.initial(old,[seed])
    ref=h.clone()
    other=ad.initial(new,[seed])
    zero=h.clone() if ad.raven or ad.name=="parcae" else other.clone()
    self_ctx=ctx(src)
    max_delta=0.
    zero_error=0.
    for d in range(1,9):
        ref=ad.step(ref,old,d)
        h=ad.step(h,old if d<=2 else self_ctx,d)
        pre=h.clone()
        _=ad.read(h,self_ctx)
        max_delta=max(max_delta,(h-ref).abs().max().item(),(h-pre).abs().max().item())
        if ad.raven or ad.name=="parcae":
            other=ad.step(other,new,d)
            zero=ad.step(zero,new,d)
            zero_error=max(zero_error,(ad.read(other,new)-ad.read(zero,new)).abs().max().item())
    report.update(self_error=max_delta,zero_error=zero_error,controls_pass=max_delta==0 and zero_error==0)
    return report

def score(ad,rows,depths,batch):
    for part in buckets(rows,batch):
        c=ad.context([v["ids"] for v in part])
        h=ad.initial(c,[v["seed"] for v in part])
        for d in range(1,max(depths)+1):
            h=ad.step(h,c,d)
            if d in depths:
                logits=ad.read(h,c)
                finite=torch.isfinite(logits).all(-1)
                if not finite.all():
                    exc=FloatingPointError("nonfinite eligibility")
                    exc.evidence=dict(depth=d,batch=len(part),failed=[
                        dict(part[i],manual_nonfinite=int((~torch.isfinite(logits[i])).sum()))
                        for i in (~finite).nonzero().flatten().tolist()])
                    raise exc
                for row,top in zip(part,logits.argmax(-1).tolist()):
                    row["top"][str(d)]=top

def candidate(ad,identifier,text,answer,seed):
    ids=ad.ids(text)
    whole=ad.ids(text+answer)
    assert whole[:-1]==ids
    return dict(id=identifier,ids=ids,gold=whole[-1],seed=seed,top={})

def eligibility(ad,out,batch):
    rec=ad.raven or ad.name=="parcae"
    if rec:
        items=[]
        for p in PAIRS:
            for side,k in [("old","old_answer"),("new","new_answer"),("control","old_answer")]:
                row=candidate(ad,p["id"],p[side],p[k],p["seed"])
                items.append(dict(row,side=side))
        score(ad,items,{ad.depth},batch)
        save(out/"p1-screen.json",items)
        print("P1 screened",len(items),flush=True)
    screen_wipes(ad,out,batch)

def screen_wipes(ad,out,batch):
    rows=[candidate(ad,p["id"],p["text"],p["answer"],p["seed"]) for p in PROMPTS]
    groups=defaultdict(list)
    for i,row in enumerate(rows):groups[len(row["ids"])].append(i)
    selected=[]
    tested=[]
    depths={ad.depth} if ad.name=="regular" else {ad.depth,32}
    for start in range(0,len(rows),256):
        block=rows[start:start+256]
        score(ad,block,depths,batch)
        for i,row in enumerate(block,start):
            if row["gold"] in row["top"].values():
                peers=[j for j in groups[len(row["ids"])] if rows[j]["gold"]!=row["gold"]]
                if peers:
                    j=min(peers,key=lambda j:(PROMPTS[i]["family"]==PROMPTS[j]["family"],digest("donor/"+row["id"]+"/"+rows[j]["id"])))
                    row["donor"]=rows[j]["id"]
                    if len(selected)<300:selected.append(row["id"])
        tested.extend(block)
        save(out/"p2-screen.json",dict(tested=tested,selected=selected))
        print("P2 screened",len(tested),"selected",len(selected),flush=True)
        if len(selected)==300:break
