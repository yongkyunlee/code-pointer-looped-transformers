"""Gated Llama down-projection adaptation of kmeng01/rome at 0874014cd9837e4365f3e6f3c71400ef11509e04.

The covariance-adjusted key and constrained value objective follow compute_u.py
and compute_v.py. The optimized value is applied through the implied outer
product during training. See ROME-LICENSE. Matrix replacement/restoration is
adapted from exposure-ledger/intervene.py at bc9119982be06a6efffba73ddcfa3ae0f2d4afe4.
"""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import json
import time
from safetensors.torch import save_file,load_file
from model import Regular,meter,torch
from generate import ROOT,span
from gate import RAW,panel,save
from trace import eligible
from tracing_summary import tracing
import torch.nn.functional as F

def tids(ad,text):
    return torch.tensor([ad.ids(text)],device='mps')

@torch.no_grad()
def moment(ad,idx):
    docs=json.loads((RAW/'corpus-regular.json').read_text())['documents']
    width=ad.layers[idx].mlp.down_proj.in_features
    stat=torch.zeros((width,width),device='mps')
    count=0
    for doc in docs:
        for i in range(0,len(doc['ids']),256):
            ids=torch.tensor([doc['ids'][i:i+256]],device='mps')
            h,ctx=ad.context(ids)
            def add(mod,args):
                x=args[0].flatten(0,1)
                stat.addmm_(x.T,x)
            hook=ad.layers[idx].mlp.down_proj.register_forward_pre_hook(add)
            try:
                for layer in ad.layers[:idx+1]:
                    h=layer(h,**ctx)
            finally:
                hook.remove()
            count+=ids.numel()
    assert count==50000
    cov=(stat/count).cpu()
    chol=torch.linalg.cholesky(cov)
    return chol,dict(tokens=count,dimension=width,sha256=sha256(cov.numpy().tobytes()).hexdigest(),
                     diagonal_mean=cov.diag().mean().item(),cholesky_min=chol.diag().min().item())

@contextmanager
def matrix_edit(proj,u,v):
    original=proj.weight
    try:
        proj.weight=torch.nn.Parameter(original.detach()+torch.outer(v,u),requires_grad=False)
        yield
    finally:
        proj.weight=original

def optimize(ad,f,idx,chol):
    base=f['base']
    kl_prompt=f['subject']+' is a'
    base_pos=span(ad.tok,base,f['subject'])[1]-1
    kl_pos=span(ad.tok,kl_prompt,f['subject'])[1]-1
    target=ad.ids(base+' '+f['target'])[-1]
    layer=ad.layers[idx]
    proj=layer.mlp.down_proj
    def prefix(text):
        h,ctx=ad.context(tids(ad,text))
        for block in ad.layers[:idx]:
            h=block(h,**ctx)
        return h,ctx
    def logits(pre,pos):
        h,ctx=pre
        for block in ad.layers[idx:]:
            h=block(h,**ctx)
        return ad.m.lm_head(ad.st.norm(h[:,pos]))
    with torch.no_grad():
        pre=prefix(base)
        klpre=prefix(kl_prompt)
        clean={}
        def capture(mod,args,out):
            clean['key']=args[0][0,base_pos].detach().clone()
            clean['value']=out[0,base_pos].detach().clone()
        hook=proj.register_forward_hook(capture)
        try:
            logits(pre,-1)
        finally:
            hook.remove()
        clean_kl=logits(klpre,kl_pos).log_softmax(-1)
        key=clean['key']
        u=torch.cholesky_solve(key.cpu()[:,None],chol)[:,0].to('mps')
        u=u/torch.dot(u,key)
        v0=clean['value'].norm()
    v=torch.zeros_like(clean['value'],requires_grad=True)
    opt=torch.optim.Adam([v],lr=.5)
    def rank_one(mod,args,out):
        return out + (args[0]@u).unsqueeze(-1)*v
    hist=[]
    hook=proj.register_forward_hook(rank_one)
    try:
        for it in range(20):
            opt.zero_grad()
            pred=logits(pre,-1).log_softmax(-1)
            edited_kl=logits(klpre,kl_pos).log_softmax(-1)
            loss=-pred[0,target]+.0625*F.kl_div(clean_kl,edited_kl,reduction='batchmean',log_target=True)+.5*v.norm()/v0.square()
            val=loss.item()
            assert torch.isfinite(loss)
            hist.append(val)
            if val<.05 or it==19:
                break
            loss.backward()
            opt.step()
            with torch.no_grad():
                v.mul_(torch.clamp(4*v0/v.norm().clamp_min(1e-20),max=1))
    finally:
        hook.remove()
    return u.detach(),v.detach(),hist

@torch.no_grad()
def evaluate(ad,record):
    f,d,p,n,r=record
    views=[('base',f['base'],f['answer'])]+[('paraphrase',t,f['answer']) for t in p['texts']]+[('neighbor',q['text'],q['answer']) for q in n['items']]+[('ripple',r['text'],f['answer'])]
    out=[]
    for name,text,answer in views:
        ids=tids(ad,text)
        logits=ad.native(ids)[0]
        assert torch.isfinite(logits).all()
        top=int(logits.argmax())
        target=ad.ids(text+' '+f['target'])[-1]
        gold=ad.ids(text+' '+answer)[-1]
        row=dict(view=name,text=text,top=top,word=ad.tok.decode([top]),gold=gold,target=target,
                 margin=(logits[target]-logits[gold]).item())
        if name=='ripple':
            row['bridge']=False
            for spelling in dict.fromkeys([f['subject'],f['subject'].removeprefix('the ')]):
                full=ad.ids(text+' '+spelling)
                expected=full[ids.shape[1]:]
                if full[:ids.shape[1]]!=ids[0].tolist() or not expected or expected[0]!=top:
                    continue
                greedy=[top]
                for j in range(1,len(expected)):
                    tokens=torch.tensor([ad.ids(text)+greedy],device='mps')
                    greedy.append(int(ad.native(tokens).argmax()))
                row['bridge'] |= greedy==expected
        out.append(row)
    return out

def delta_path(fid):
    return RAW/'deltas'/(sha256(fid.encode()).hexdigest()[:20]+'.safetensors')

def main():
    assert all(r['thought_exact'] and r['weight_exact'] for r in json.loads((RAW/'noops.json').read_text()))
    wanted={f['id'] for f in eligible()}
    info=tracing(RAW/'trace.jsonl',wanted)
    save(RAW/'tracing-selection.json',info)
    assert info['strongest'] is not None
    idx=info['strongest']-1
    stats={}
    (RAW/'deltas').mkdir(exist_ok=True)
    path=RAW/'validation.jsonl'
    done={json.loads(line)['id'] for line in path.read_text().splitlines()} if path.exists() else set()
    torch.set_num_threads(4)
    with meter(stats):
        ad=Regular()
        # Repeat both identity paths at the selected layer, on an actual
        # fact subject, before fitting the first nonzero update.
        with torch.no_grad():
            fact=next(rec[0] for rec in panel() if rec[0]['id']=='capital/France')
            ids=tids(ad,fact['base'])
            subject=slice(*span(ad.tok,fact['base'],fact['subject']))
            bank=[]
            reference=ad.replay(ids,record=bank,site=idx,subject=subject)
            thought=ad.replay(ids,patch=bank[0],site=idx,subject=subject)
            proj=ad.layers[idx].mlp.down_proj
            with matrix_edit(proj,torch.ones(proj.in_features,device='mps'),torch.zeros(proj.out_features,device='mps')):
                weight=ad.replay(ids)
            identity=dict(fact=fact['id'],span=[subject.start,subject.stop],layer=idx+1,
                thought_exact=torch.equal(reference.view(torch.int32),thought.view(torch.int32)),
                weight_exact=torch.equal(reference.view(torch.int32),weight.view(torch.int32)))
            save(RAW/'selected-site-identity.json',identity)
            assert identity['thought_exact'] and identity['weight_exact']
        chol,receipt=moment(ad,idx)
        save(RAW/'moment.json',receipt)
        print('moment',receipt,'layer',idx+1,flush=True)
        with path.open('a') as stream:
            for rec in panel():
                f=rec[0]
                fid=f['id']
                if fid not in wanted or fid in done:
                    continue
                u,v,hist=optimize(ad,f,idx,chol)
                path_delta=delta_path(fid)
                save_file(dict(key=u.cpu().contiguous(),value=v.cpu().contiguous()),str(path_delta),metadata=dict(fact=fid,layer=str(idx+1),orientation='down.weight += outer(value,key)'))
                proj=ad.layers[idx].mlp.down_proj
                norm=(u.norm()*v.norm()/proj.weight.norm()).item()
                with matrix_edit(proj,u,v):
                    views=evaluate(ad,rec)
                row=dict(id=fid,model='regular',layer=idx+1,scale=1,relative_frobenius=norm,loss=hist,
                    delta=path_delta.relative_to(ROOT).as_posix(),sha256=sha256(path_delta.read_bytes()).hexdigest(),views=views)
                stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
                stream.flush()
                done.add(fid)
                if len(done)%10==0:
                    print('validated',len(done),flush=True)
    save(RAW/'validation-environment.json',stats)

if __name__=='__main__':
    main()
