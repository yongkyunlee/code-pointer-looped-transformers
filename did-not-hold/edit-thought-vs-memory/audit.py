"""Recompute summary.json from the raw evidence and replay one saved rank-one change."""
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
import argparse
import json
import re
import numpy as np
from safetensors import safe_open
from generate import ROOT,PINS,span,tokenizer
from tracing_summary import tracing

RAW=ROOT/'raw'
def read(path):
    return json.loads(path.read_text())
def lines(path):
    return [json.loads(s) for s in path.read_text().splitlines()]
def export(obj):
    return json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n'
def digest(path):
    return sha256(path.read_bytes()).hexdigest()
def interval(values):
    values=np.asarray(values,dtype=float)
    if len(values)==0:
        return None
    rng=np.random.default_rng(11038)
    samples=values[rng.integers(0,len(values),(10000,len(values)))].mean(axis=1)
    return dict(mean=float(values.mean()),ci95=np.quantile(samples,[.025,.975]).tolist(),facts=len(values))
def scalar(rows,key):
    v=[r[key] for r in rows if r[key] is not None]
    return interval(v)
def trace_intervals(raw, chosen):
    # Resample all sites of each fact together; normalize inside each draw.
    grid=sorted(tuple(site[:3]) for site in raw[0]['sites'])
    vals=np.array([[site[3:] for site in sorted(r['sites'],key=lambda v:tuple(v[:3]))] for r in raw])
    numerator=vals[:,:,2]-vals[:,:,1]
    denominator=vals[:,:,0]-vals[:,:,1]
    rng=np.random.default_rng(11038)
    draws=rng.integers(0,len(raw),(10000,len(raw)))
    weights=np.array([np.bincount(row,minlength=len(raw)) for row in draws])
    den=weights @ denominator
    scaled=np.divide(weights @ numerator,den,out=np.full(den.shape,np.nan),where=den>0)
    site_intervals=[]
    for i,(layer,kind,position) in enumerate(grid):
        valid=scaled[:,i]
        valid=valid[np.isfinite(valid)]
        site_intervals.append(dict(layer=layer+1,kind=kind,position=position,
            ci95=np.quantile(valid,[.025,.975]).tolist() if len(valid) else None,valid_draws=len(valid)))
    idx=grid.index((chosen-1,'mlp','subject'))
    return dict(sites=site_intervals,selected_site_clean_loss=interval(denominator[:,idx]),
                selected_site_absolute_gain=interval(numerator[:,idx]))

def metrics(rows):
    keys=['efficacy','generalization','clean_specificity','specificity','neighbor_change','ripple','bridge','ripple_successful_edits']
    out={k:scalar(rows,k) for k in keys}
    out['counts']=dict(facts=len(rows),taken_up=sum(r['efficacy'] for r in rows),undone=sum(r['original'] for r in rows),
        broken=sum(1-r['efficacy']-r['original'] for r in rows),para_target=sum(r['para_hits'] for r in rows),para_total=2*len(rows),
        neighbor_clean=sum(r['neighbor_clean'] for r in rows),neighbor_edited=sum(r['neighbor_hits'] for r in rows),neighbor_total=5*len(rows),
        ripple_target=sum(r['ripple'] or 0 for r in rows),ripple_total=sum(r['ripple'] is not None for r in rows),
        successful_ripple_target=sum(r['ripple_successful_edits'] or 0 for r in rows),successful_ripple_total=sum(r['ripple_successful_edits'] is not None for r in rows))
    return out

def summary():
    panels=[ROOT,*sorted((ROOT/'panels').iterdir())]
    for folder in panels:
        files={p.name for p in folder.glob('*.jsonl') if p.name!='bridge-alternates.jsonl'}
        for line in (folder/'inputs.sha256').read_text().splitlines():
            h,name=line.split()
            assert h==digest(folder/name)
            files.remove(name)
        assert not files
    assert digest(ROOT/'bridge-alternates.jsonl')==(ROOT/'bridge-alternates.sha256').read_text().split()[0]
    data={k:{i['id']:i for i in lines(ROOT/(k+'.jsonl'))} for k in ['facts','donors','paraphrases','neighbors','ripples']}
    facts=data['facts']
    assert len(facts)>=300 and all(set(v)==set(facts) for v in data.values())
    clean={r['text']:r for r in read(RAW/'clean.json')}
    tok=tokenizer('regular')
    def ids(text):
        return tok.encode(text,add_special_tokens=False).ids
    for r in clean.values():
        assert r['ids']==ids(r['text']) and r['ids']+[r['gold']]==ids(r['text']+' '+r['answer'])
    def ok(t):
        return clean[t]['top']==clean[t]['gold']
    screen=defaultdict(Counter)
    eligible=[]
    for fid,f in facts.items():
        rel=f['relation']
        d=data['donors'][fid]
        base,donor=f['base'],d['text']
        x,y=ids(base),ids(donor)
        a,b=span(tok,base,f['subject'])
        c,e=span(tok,donor,d['subject'])
        assert (a,b)==(c,e) and x[:a]==y[:c] and x[b:]==y[e:] and x!=y
        assert d['answer']==f['target']!=f['answer'] and d['donor_id'].split('/')[0]==rel
        assert len({n['subject'] for n in data['neighbors'][fid]['items']})==5
        para=data['paraphrases'][fid]['texts']
        assert len(set(para))==2
        keep=ok(base) and ok(donor) and any(ok(t) for t in para)
        for k,v in [('candidates',1),('base_correct',ok(base)),('both_base_donor',ok(base) and ok(donor)),('eligible',keep)]:
            screen[rel][k]+=v
        if keep:
            eligible.append(fid)
    wanted={f for f in eligible if screen[facts[f]['relation']]['eligible']>=40}
    parity=read(RAW/'parity.json')
    noop=read(RAW/'noops.json')
    assert len(parity)==len(noop)==20 and [r['text'] for r in parity]==(ROOT/'heldout.txt').read_text().splitlines()
    assert all(r['finite'] and not r['outside'] and r['native_top']==r['replay_top'] for r in parity)
    assert all(r['thought_exact'] and r['weight_exact'] for r in noop)
    trace=tracing(RAW/'trace.jsonl',wanted)
    assert trace==read(RAW/'tracing-selection.json')
    corpus=read(RAW/'corpus-regular.json')
    assert sum(len(doc['ids']) for doc in corpus['documents'])==50000 and read(RAW/'moment.json')['tokens']==50000
    selected=read(RAW/'selected-site-identity.json')
    assert selected['layer']==trace['strongest'] and selected['weight_exact'] and selected['thought_exact']
    raw=lines(RAW/'validation.jsonl')
    assert len(raw)==len(wanted) and {r['id'] for r in raw}==wanted
    byfact=[]
    france=None
    named_bridges=[]
    frozen_ripple=[]
    neighbor_losses=neighbor_gains=0
    for r in raw:
        fid=r['id']
        f=facts[fid]
        assert digest(ROOT/r['delta'])==r['sha256'] and r['layer']==trace['strongest'] and r['scale']==1
        with safe_open(str(ROOT/r['delta']), framework='numpy') as saved:
            assert set(saved.keys())=={'key','value'} and saved.metadata()['fact']==fid
            assert int(saved.metadata()['layer'])==trace['strongest']
            for name,width in [('key',8192),('value',2048)]:
                vector=saved.get_tensor(name)
                assert vector.shape==(width,) and vector.dtype==np.float32 and np.isfinite(vector).all()
            assert r['relative_frobenius']>0 and all(np.isfinite(r['loss']))
        views=r['views']
        assert Counter(v['view'] for v in views)=={'base':1,'neighbor':5,'ripple':1,'paraphrase':2}
        base=views[0]
        assert base['text']==f['base']
        ps=[v for v in views if v['view']=='paraphrase']
        ns=[v for v in views if v['view']=='neighbor']
        ripple=views[-1]
        assert [v['text'] for v in ps]==data['paraphrases'][fid]['texts']
        assert [v['text'] for v in ns]==[n['text'] for n in data['neighbors'][fid]['items']]
        assert ripple['text']==data['ripples'][fid]['text']
        for v in views:
            assert v['gold']==clean[v['text']]['gold'] and v['target']==ids(v['text']+' '+f['target'])[-1]
        eff=int(base['top']==base['target'])
        orig=int(base['top']==base['gold'])
        nclean=sum(ok(v['text']) for v in ns)
        nhit=sum(v['top']==v['gold'] for v in ns)
        phit=sum(v['top']==v['target'] for v in ps)
        if ok(ripple['text']):
            frozen_ripple.append(int(ripple['top']==ripple['target']))
        neighbor_losses+=sum(ok(v['text']) and v['top']!=v['gold'] for v in ns)
        neighbor_gains+=sum(not ok(v['text']) and v['top']==v['gold'] for v in ns)
        # A clue that spells out the subject lets the prompt skip the first hop.
        spelled_out=bool(re.search(r'(?<!\w)'+re.escape(f['subject'].removeprefix('the '))+r'(?!\w)',ripple['text'],re.I))
        if spelled_out:
            named_bridges.append(dict(id=fid,text=ripple['text'],clean_correct=ok(ripple['text'])))
        rr=int(ripple['top']==ripple['target']) if ok(ripple['text']) and not spelled_out else None
        byfact.append(dict(id=fid,relation=f['relation'],answer=f['answer'],target=f['target'],edited_word=base['word'].strip(),
            outcome='taken up' if eff else ('undone' if orig else 'broken'),logit_difference=base['margin'],relative_frobenius=r['relative_frobenius'],efficacy=eff,original=orig,neighbor_clean=nclean,neighbor_hits=nhit,
            clean_specificity=nclean/5,specificity=nhit/5,neighbor_change=(nhit-nclean)/5,para_hits=phit,generalization=phit/2,
            ripple=rr,ripple_successful_edits=rr if eff else None,bridge=int(ripple['bridge']) if rr is not None else None))
        if fid=='capital/France':
            france=dict(base=base['word'].strip(),ripple=ripple['word'].strip(),clean_base=tok.decode([clean[base['text']]['top']]).strip(),
                clean_ripple=tok.decode([clean[ripple['text']]['top']]).strip(),target=f['target'],relative_frobenius=r['relative_frobenius'])
    corrections=read(RAW/'bridge-check.json')['records']
    assert {r['id'] for r in corrections}=={r['id'] for r in named_bridges}
    for r in corrections:
        saved=next(f for f in raw if f['id']==r['id'])
        assert r['delta_sha256']==saved['sha256']
    qualified=[r for r in corrections if r['gold']==r['clean_top']]
    corrected_ripple=[r['ripple'] for r in byfact if r['ripple'] is not None]+[int(r['edited_top']==r['target']) for r in qualified]
    totals=metrics(byfact)
    totals['neighbor_losses']=neighbor_losses
    totals['neighbor_gains']=neighbor_gains
    passed=totals['efficacy']['mean']>=.9 and totals['neighbor_change']['mean']>=-.1
    env={k:read(RAW/(k+'-environment.json')) for k in ['gate','trace','validation']}
    env['alternate_bridge_check']=read(RAW/'bridge-check.json')['stats']
    return dict(regular_validation_passed=passed,status='regular validation passed' if passed else 'stopped at regular ROME validation',
        eligibility=screen,tracing=trace,tracing_bootstrap=trace_intervals(lines(RAW/'trace.jsonl'),trace['strongest']),validation=totals,
        frozen_ripple=dict(hits=sum(frozen_ripple),**interval(frozen_ripple)),
        corrected_ripple=dict(hits=sum(corrected_ripple),**interval(corrected_ripple)),
        named_bridge_exclusions=named_bridges,alternate_bridge_check=dict(tested=len(corrections),clean_correct=len(qualified),
            edited_target=sum(r['edited_top']==r['target'] for r in qualified),bridge=sum(r['bridge'] for r in qualified)),validation_relative_frobenius=dict(
            minimum=min(r['relative_frobenius'] for r in raw),median=float(np.median([r['relative_frobenius'] for r in raw])),
            maximum=max(r['relative_frobenius'] for r in raw)),by_relation={rel:metrics([r for r in byfact if r['relation']==rel]) for rel in sorted({r['relation'] for r in byfact})},
        fact_readouts=byfact,france=france,parity=dict(prompts=20,max_gap=max(r['max_gap'] for r in parity)),noops=dict(prompts=20,selected_site=selected),
        moments=read(RAW/'moment.json'),model_revisions=PINS,rome_revision='0874014cd9837e4365f3e6f3c71400ef11509e04',
        peak_metal_bytes=max(e['peak_metal_driver_bytes'] for e in env.values()),gpu_process_wall_seconds=sum(e['wall_seconds'] for e in env.values()),
        stages={k:{x:e[x] for x in ('peak_metal_driver_bytes','wall_seconds')} for k,e in env.items()})

def replay():
    from rome import Regular,meter,matrix_edit,panel,evaluate,torch,load_file
    record=next(iter(lines(RAW/'validation.jsonl')))
    rec=next(rec for rec in panel() if rec[0]['id']==record['id'])
    stats={}
    with meter(stats),torch.inference_mode():
        ad=Regular()
        delta=load_file(str(ROOT/record['delta']))
        layer=ad.layers[record['layer']-1].mlp.down_proj
        with matrix_edit(layer,delta['key'].to('mps'),delta['value'].to('mps')):
            views=evaluate(ad,rec)
        native=ad.native(torch.tensor([ad.ids(rec[0]['base'])],device='mps')).argmax().item()
        assert views==record['views'] and native==views[0]['gold']
    receipt=dict(id=record['id'],matrix_restored=True,views_reproduced=len(views),sha256=record['sha256'],**stats)
    print(export(receipt))
    return receipt

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--write',action='store_true')
    ap.add_argument('--offline-only',action='store_true',help='Verify recorded files without a Metal replay')
    args=ap.parse_args()
    result=export(summary())
    if args.write:
        (ROOT/'summary.json').write_text(result)
    else:
        assert (ROOT/'summary.json').read_text()==result
    if not args.offline_only:
        receipt=replay()
        if args.write:
            (RAW/'replay-receipt.json').write_text(export(receipt))
    print('Verified summary and hashes.')
