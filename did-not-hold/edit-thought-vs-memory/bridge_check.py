"""Freeze alternate clues by a lexical rule and score them independently of the original gate."""
from hashlib import sha256
import json
import re
from generate import ROOT,prompts,source,rows_json
def named(f,text):
    subject=f['subject'].removeprefix('the ')
    return bool(re.search(r'(?<!\w)'+re.escape(subject)+r'(?!\w)',text,re.I))
def generate():
    alts=dict(source('bridge-alternates.tsv'))
    out={}
    for folder in [ROOT,*sorted((ROOT/'panels').iterdir())]:
        fs={f['id']:f for f in map(json.loads,(folder/'facts.jsonl').read_text().splitlines())}
        for r in map(json.loads,(folder/'ripples.jsonl').read_text().splitlines()):
            f=fs[r['id']]
            if named(f,r['text']):
                alt=prompts(f['relation'],alts[f['subject']])[0]
                assert not named(f,alt)
                out[f['id']]=dict(id=f['id'],original=r['text'],alternate=alt)
    path=ROOT/'bridge-alternates.jsonl'
    rows_json(path,[out[k] for k in sorted(out)])
    (ROOT/'bridge-alternates.sha256').write_text(sha256(path.read_bytes()).hexdigest()+'  '+path.name+'\n')
def check_regular():
    from model import Regular,meter,torch
    from rome import matrix_edit,load_file,tids
    from gate import RAW,save
    records={r['id']:r for r in map(json.loads,(RAW/'validation.jsonl').read_text().splitlines())}
    facts={r['id']:r for r in map(json.loads,(ROOT/'facts.jsonl').read_text().splitlines())}
    measured=[]
    stats={}
    with meter(stats),torch.inference_mode():
        ad=Regular()
        for alt in map(json.loads,(ROOT/'bridge-alternates.jsonl').read_text().splitlines()):
            fid=alt['id']
            if fid not in records:
                continue
            r=records[fid]
            f=facts[fid]
            text=alt['alternate']
            ids=tids(ad,text)
            gold=ad.ids(text+' '+f['answer'])
            target=ad.ids(text+' '+f['target'])
            assert gold[:-1]==target[:-1]==ids[0].tolist()
            clean=ad.native(ids)[0]
            delta=load_file(str(ROOT/r['delta']))
            with matrix_edit(ad.layers[r['layer']-1].mlp.down_proj,delta['key'].to('mps'),delta['value'].to('mps')):
                edited=ad.native(ids)[0]
                entity=ad.ids(text+' '+f['subject'])
                assert entity[:ids.shape[1]]==ids[0].tolist()
                generated=[int(edited.argmax())]
                for j in range(1,len(entity)-ids.shape[1]):
                    if generated!=entity[ids.shape[1]:ids.shape[1]+j]:
                        break
                    generated.append(int(ad.native(torch.tensor([ids[0].tolist()+generated],device='mps')).argmax()))
            measured.append(dict(**alt,clean_top=int(clean.argmax()),edited_top=int(edited.argmax()),gold=gold[-1],target=target[-1],
                                 bridge=generated==entity[ids.shape[1]:],margin=(edited[target[-1]]-edited[gold[-1]]).item(),delta_sha256=r['sha256']))
    save(RAW/'bridge-check.json',dict(records=measured,stats=stats))

if __name__=='__main__':
    import sys
    if sys.argv[1:]==['--measure']:
        check_regular()
    else:
        generate()
