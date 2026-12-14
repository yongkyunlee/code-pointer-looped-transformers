"""Recompute the complete M8 summary from a raw directory or the results ZIP."""
import argparse
import csv
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

PROMPT_HASH = "01f6d36a22d5efd7c70416f40f4b7f433aadd8ebfa5640299b42a83ba04f01ae"
MODELS = {"ouro":(24,8), "qwen":(7,4)}


def first_hit(sim, threshold):
    crossed = sim >= threshold
    return np.where(crossed.any(axis=1),crossed.argmax(axis=1)+1,0)


def numbers(arr):
    return np.asarray(arr).tolist()


def group_stats(mask, sim, foil, threshold, ends, chosen, greedy):
    hits, false_hits = (first_hit(v[mask],threshold) for v in [sim,foil])
    cumulative = lambda first: ((first[:,None]>0) & (first[:,None]<=ends)).sum(axis=0).tolist()
    return dict(n=int(mask.sum()),mean_cosine=numbers(sim[mask].mean(axis=0,dtype=np.float64)),
                cumulative=cumulative(hits),foil_cumulative=cumulative(false_hits),
                above_at_exit=numbers((sim[mask][:,ends-1]>=threshold).sum(axis=0)),
                foil_above_at_exit=numbers((foil[mask][:,ends-1]>=threshold).sum(axis=0)),
                clean_correct=numbers(chosen[mask,0].sum(axis=0)),typo_correct=numbers(chosen[mask,1].sum(axis=0)),
                clean_greedy_correct=numbers(greedy[mask,0].sum(axis=0)),
                typo_greedy_correct=numbers(greedy[mask,1].sum(axis=0)))


def primary(data, sim, threshold):
    severities=np.array([r["edits"] for r in data])
    blocks=np.array([r["block"] for r in data])
    first=first_hit(sim,threshold)
    gain=(first>24) & (first<=96)
    counts=np.zeros(10000)
    rng=np.random.Generator(np.random.PCG64(418604))
    for severity in (2,3):
        mask=severities==severity
        units=np.unique(blocks[mask])
        sizes=[int((blocks==b).sum()) for b in units]
        assert all(size==2 for size in sizes)
        increments=np.array([gain[blocks==b].sum() for b in units])
        counts+=rng.choice(increments,size=(len(counts),len(units))).sum(axis=1)
    mask=severities>1
    n=int(mask.sum())
    assert n==266
    a=int(((first>0)&(first<=24)&mask).sum())
    b=int(((first>0)&(first<=96)&mask).sum())
    lo,hi=np.quantile(100*counts/n,[.025,.975]).tolist()
    decision="supports_material_gain" if lo>5 else "refutes_material_gain" if hi<5 else "inconclusive"
    return dict(n=n,blocks=n//2,loop1=a,loop4=b,new=b-a,gain_pp=100*(b-a)/n,
                paired_95_ci_pp=[lo,hi],decision=decision)


def summarize(read, item_rows):
    get=lambda key:json.loads(read(key))
    assert hashlib.sha256(read("prompts.json")).hexdigest()==PROMPT_HASH
    data=get("prompts.json")
    rows=data["test"]
    ids=[r["id"] for r in rows]
    severity=np.array([r["edits"] for r in rows])
    truth=np.array([r["yes"] for r in rows])
    assert ids==[f"t{i:03}" for i in range(400)]
    assert all(row["block"]==i//2 and row["edits"]==rows[i^1]["edits"] for i,row in enumerate(rows))
    assert np.array_equal(truth.reshape(200,2),np.tile([True,False],(200,1)))
    result=dict(prompt_sha256=PROMPT_HASH,models={})
    for model,(stride,nstage) in MODELS.items():
        tag=f"raw/{model}-"
        gate=get(tag+"gate.json")
        assert gate["passed"] and len(gate["checks"])==(3 if model=="ouro" else 1)
        for c in gate["checks"]:
            assert c["hooked_logits_identical"] and c["projection_top1_identical"] and c["finite"]
            assert c["max_projection_error"]<=0.05
        assert [c["visits"] for c in gate["checks"]]==([24,96,192] if model=="ouro" else [28])
        frozen=get(tag+"threshold.json")
        cal_bytes=read(tag+"calibration.npz")
        assert hashlib.sha256(cal_bytes).hexdigest()==frozen["calibration_sha256"]
        with np.load(BytesIO(cal_bytes)) as file:
            cal=file["similarity"]
            assert file["mean"].shape[0]==stride*nstage and np.isfinite(file["mean"]).all()
        ends=np.arange(1,nstage+1)*stride
        assert cal.shape==(80,ends[-1]) and frozen["passes"]==ends[:4].tolist()
        threshold=float(np.quantile(cal[:,ends[:4]-1].astype(np.float64),.1))
        assert threshold==frozen["threshold"] and frozen["prompts_sha256"]==PROMPT_HASH
        with np.load(BytesIO(read(tag+"test.npz"))) as file:
            sim,foil,logits,top,last,pieces,positions,lengths=[file[k] for k in
                ("similarity","foil","logits","top_ids","last_ids","pieces","positions","lengths")]
        assert sim.shape==foil.shape==(400,ends[-1]) and logits.shape==(400,2,nstage,2)
        assert top.shape==logits.shape[:-1] and last.shape==pieces.shape==positions.shape==lengths.shape==(400,2)
        assert (pieces>=1).all() and (positions<lengths-1).all() and (positions>=pieces-1).all()
        assert np.isfinite(logits).all() and all((np.abs(v)<=1.00001).all() for v in (cal,sim,foil))
        chosen=(logits[...,0]>logits[...,1])==truth[:,None,None]
        greedy=top==np.where(truth,*gate["answer_ids"])[:,None,None]
        same=last[:,0]==last[:,1]
        masks={"all":severity>0, "hard":severity>=2,"same_final_id":same,"changed_final_id":~same,
               "single_swap":np.array([r["operations"]==["swap"] for r in rows])}
        masks.update({f"edit{i}":severity==i for i in [1,2,3]})
        groups={k:group_stats(m,sim,foil,threshold,ends,chosen,greedy) for k,m in masks.items()}
        receipts=[get(tag+phase+"-receipt.json") for phase in ("gate","calibration","test")]
        for r in receipts:
            assert r["complete"] and r["device"]=="mps" and r["prompt_sha256"]==PROMPT_HASH
            assert hashlib.sha256(read("run.py")).hexdigest()==r["runner_sha256"]
        first, wrong_first = first_hit(sim,threshold), first_hit(foil,threshold)
        for i, row in enumerate(rows):
            p = int(first[i])
            item_rows.append(dict(model=model, id=row["id"], block=row["block"], edits=row["edits"],
                clean_word=row["clean"]["word"], typo=row["typo"]["word"], gold="Yes" if truth[i] else "No",
                first_pass=p or None, first_loop=(p-1)//24+1 if model=="ouro" and p else None,
                wrong_word_first_pass=int(wrong_first[i]) or None, clean_tokens=int(pieces[i,0]),
                typo_tokens=int(pieces[i,1]), same_last_token=bool(same[i]),
                clean_answers=" ".join("Yes" if y>n else "No" for y,n in logits[i,0]),
                typo_answers=" ".join("Yes" if y>n else "No" for y,n in logits[i,1])))
        result["models"][model]=dict(threshold=threshold,readout_passes=numbers(ends),groups=groups,
            split_into_more_tokens=int((pieces[:,1]>pieces[:,0]).sum()),
            calibration_mean=numbers(cal.mean(axis=0,dtype=np.float64)),
            calibration_above_at_exit=numbers((cal[:,ends-1]>=threshold).sum(axis=0)),
            peak_driver_bytes=max(r["peak_driver_bytes"] for r in receipts),
            peak_rss_bytes=max(r["peak_rss_bytes"] for r in receipts),wall_seconds=sum(r["seconds"] for r in receipts),
            model_revision=receipts[-1]["revision"])
        if model=="ouro":
            result["primary"]=primary(rows,sim,threshold)
            first=first_hit(sim,threshold)
            result["sentence"]=[]
            for item_id in data["figure_ids"]:
                i=ids.index(item_id)
                v=rows[i]["clean"]
                p=int(first[i])
                result["sentence"].append(dict(id=item_id,clean=v["word"],typo=rows[i]["typo"]["word"],
                            edits=rows[i]["edits"],first_pass=p or None,loop=(p-1)//24+1 if p else None,
                            native_max=float(sim[i,:96].max()),extension_max=float(sim[i,96:].max())))
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("input",type=Path,help="experiment directory or results ZIP")
    p.add_argument("--out",type=Path)
    p.add_argument("--items",type=Path,help="write the first crossings and all forced-choice answers by item")
    args=p.parse_args()
    items=[]
    if args.input.is_dir():
        out=summarize(lambda key:(args.input/key).read_bytes(),items)
    else:
        with ZipFile(args.input) as archive:
            out=summarize(archive.read,items)
    if args.items:
        with args.items.open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(items[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(items)
    payload=json.dumps(out,indent=2,allow_nan=False)+"\n"
    if args.out:
        args.out.write_text(payload)
    else:
        print(payload,end="")
