"""Actual one-site restorations. Each row in the intervention batch names one site."""
from collections import defaultdict
from contextlib import ExitStack
from itertools import product
from hashlib import sha256
import json
from model import Regular,meter,torch
from generate import ROOT,span,digest
from gate import RAW,panel,save

def eligible():
    clean={r['text']:r for r in json.loads((RAW/'clean.json').read_text())}
    def ok(t):
        return clean[t]['gold']==clean[t]['top']
    groups=defaultdict(list)
    for f,d,p,n,r in panel():
        if ok(f['base']) and ok(d['text']) and any(ok(t) for t in p['texts']):
            groups[f['relation']].append(f)
    return [f for rows in groups.values() if len(rows)>=40 for f in rows]

def trace(ad,f,std):
    ids=torch.tensor([ad.ids(f['base'])],device='mps')
    left,right=span(ad.tok,f['base'],f['subject'])
    sites=list(product(range(len(ad.layers)),['residual','mlp','attention'],['subject','last']))
    gold=ad.ids(f['base']+' '+f['answer'])[-1]
    seed=int(digest('corrupt/'+f['id'])[:8],16)
    gen=torch.Generator().manual_seed(seed)
    noise=torch.randn((right-left,ad.m.config.hidden_size),generator=gen).to('mps')*(3*std)
    results=[]
    for start in range(0,len(sites),24):
        chunk=sites[start:start+24]
        interventions=defaultdict(list)
        for row,(layer,kind,pos) in enumerate(chunk,2):
            interventions[layer,kind].append((row,right-1 if pos=='subject' else -1))
        with ExitStack() as hooks:
            def hook(mod,fn):
                hooks.callback(mod.register_forward_hook(fn).remove)
            def corrupt(mod,args,out):
                out=out.clone()
                out[1:,left:right]+=noise
                return out
            hook(ad.st.embed_tokens,corrupt)
            for (idx,kind),pairs in interventions.items():
                layer=ad.layers[idx]
                mod={'residual':layer,'mlp':layer.mlp,'attention':layer.self_attn}[kind]
                def restore(mod,args,out,pairs=pairs):
                    tensor=out[0] if isinstance(out,tuple) else out
                    tensor=tensor.clone()
                    for row,pos in pairs:
                        tensor[row,pos]=tensor[0,pos]
                    return (tensor,*out[1:]) if isinstance(out,tuple) else tensor
                hook(mod,restore)
            prob=ad.native(ids.expand(len(chunk)+2,-1).contiguous()).softmax(-1)[:,gold].tolist()
        for (idx,kind,pos),p in zip(chunk,prob[2:],strict=True):
            results.append([idx,kind,pos,prob[0],prob[1],p])
    return dict(id=f['id'],noise_seed=seed,sites=results)

def main():
    stats={}
    data=RAW/'trace.jsonl'
    done=set()
    if data.exists():
        done={json.loads(line)['id'] for line in data.read_text().splitlines()}
    with meter(stats),torch.inference_mode():
        ad=Regular()
        std=ad.st.embed_tokens.weight.std().item()
        stats['embedding_sd']=std
        with data.open('a') as stream:
            for f in eligible():
                if f['id'] in done:
                    continue
                stream.write(json.dumps(trace(ad,f,std),separators=(',',':'),allow_nan=False)+'\n')
                stream.flush()
                done.add(f['id'])
                if len(done)%25==0:
                    print('traced',len(done),flush=True)
    save(RAW/'trace-environment.json',stats)
    print('completed',len(done),sha256(data.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':
    main()
