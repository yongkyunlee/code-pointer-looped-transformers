"""Offline FP32 gates; eligibility uses M1's whole-vocabulary argmax and contextual gold ID."""
from collections import Counter, defaultdict
from importlib.metadata import distributions
from pathlib import Path
import json
import platform
import subprocess
from model import Regular,meter,torch
from generate import ROOT,PINS

RAW=ROOT/'raw'
def save(path,obj):
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n')
    tmp.replace(path)
def rows(name):
    return [json.loads(line) for line in (ROOT/(name+'.jsonl')).read_text().splitlines()]
def panel():
    return list(zip(*(rows(n) for n in ('facts','donors','paraphrases','neighbors','ripples')),strict=True))

def parity(ad):
    records=[]
    for text in (ROOT/'heldout.txt').read_text().splitlines():
        ids=torch.tensor([ad.ids(text)],device='mps')
        native=ad.native(ids)
        manual=ad.replay(ids)
        diff=(manual-native).abs()
        finite=bool(torch.isfinite(native).all() & torch.isfinite(manual).all())
        records.append(dict(text=text,max_gap=diff.max().item(),native_top=native.argmax().item(),
            replay_top=manual.argmax().item(),finite=finite,outside=int((diff>.001+.0001*native.abs()).sum())))
    save(RAW/'parity.json',records)
    return all(r['finite'] and r['native_top']==r['replay_top'] and r['outside']==0 for r in records)

def noops(ad):
    records=[]
    for text in (ROOT/'heldout.txt').read_text().splitlines():
        ids=torch.tensor([ad.ids(text)],device='mps')
        bank=[]
        clean=ad.replay(ids,record=bank)
        thought=ad.replay(ids,patch=bank[0])
        proj=ad.layers[7].mlp.down_proj
        original=proj.weight
        lhs=torch.zeros(original.shape[0],device=original.device)
        rhs=torch.ones(original.shape[1],device=original.device)
        try:
            proj.weight=torch.nn.Parameter(original+torch.outer(lhs,rhs),requires_grad=False)
            weight=ad.replay(ids)
        finally:
            proj.weight=original
        records.append(dict(text=text,thought_gap=(thought-clean).abs().max().item(),
            weight_gap=(weight-clean).abs().max().item(),thought_exact=torch.equal(thought.view(torch.int32),clean.view(torch.int32)),
            weight_exact=torch.equal(weight.view(torch.int32),clean.view(torch.int32))))
    save(RAW/'noops.json',records)
    return all(r['thought_exact'] and r['weight_exact'] for r in records)

def screen(ad):
    # M1 score(), buckets() and candidate(), adapted for several views per fact.
    items=panel()
    unique={}
    def add(text,answer):
        ids=ad.ids(text)
        whole=ad.ids(text+' '+answer)
        assert whole[:-1]==ids
        unique[text]=dict(text=text,ids=ids,gold=whole[-1],answer=answer)
    for f,d,p,n,r in items:
        assert len({a['id'] for a in (f,d,p,n,r)})==1
        for text in [f['base'],*p['texts'],r['text']]:
            add(text,f['answer'])
        add(d['text'],d['answer'])
        for item in n['items']:
            add(item['text'],item['answer'])
    groups=defaultdict(list)
    for v in unique.values():
        groups[len(v['ids'])].append(v)
    for group in groups.values():
        for i in range(0,len(group),8):
            batch=group[i:i+8]
            logits=ad.native(torch.tensor([x['ids'] for x in batch],device='mps'))
            assert torch.isfinite(logits).all()
            for row,top in zip(batch,logits.argmax(-1).tolist(),strict=True):
                row['top']=top
    save(RAW/'clean.json',list(unique.values()))
    def ok(text):
        return unique[text]['top']==unique[text]['gold']
    counts=Counter(f['relation'] for f,d,p,n,r in items if ok(f['base']) and ok(d['text']) and any(ok(t) for t in p['texts']))
    print('CLEAN ELIGIBLE BEFORE EDIT',dict(counts),flush=True)
    return counts

def main():
    RAW.mkdir(exist_ok=True)
    stats=dict(model=PINS['regular'],python=platform.python_version(),platform=platform.platform(),
        packages={d.metadata['Name']:d.version for d in distributions() if d.metadata['Name']},
        hardware={k:subprocess.check_output(['sysctl','-n',k],text=True).strip() for k in ['hw.model','hw.memsize','machdep.cpu.brand_string']})
    torch.set_num_threads(4)
    with meter(stats),torch.inference_mode():
        ad=Regular()
        clean=parity(ad)
        print('PARITY',clean,flush=True)
        if clean:
            counts=screen(ad)
            if any(v>=40 for v in counts.values()):
                print('NO-OP',noops(ad),flush=True)
    save(RAW/'gate-environment.json',stats)
if __name__=='__main__':
    main()
