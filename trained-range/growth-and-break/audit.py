"""Rebuild the M5 summary from the archived records without using a GPU."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from clozes import classify, PROMPTS

ORIGINAL = {"ouro": (23,"00zi, France top token"),
            "regular": (8,"00zv, sampled completions"),
            "nanbeige": (3,"00zx, exact booking calls")}
PROMPT_HASH = "dd2590f9eab486ef7ce602ce034afcc55c867684e86b2e82e8915c605732bbe9"
MODEL_HASH = "385c037c3cbaa21065f2e5f2b0767822758a2f0642af6cf7b1948f7551a44ada"


class Records:
    def __init__(self,source):
        self.source=Path(source)
        self.zip=ZipFile(self.source) if self.source.is_file() else None
        self.names=self.zip.namelist() if self.zip else [
            p.relative_to(self.source).as_posix() for p in self.source.rglob("*") if p.is_file()]

    def read(self,key):
        return self.zip.read(key) if self.zip else (self.source/key).read_bytes()

    def obj(self,key):
        return json.loads(self.read(key))

    def paths(self,prefix,suffix=".json"):
        return sorted(n for n in self.names if n.startswith(prefix) and n.endswith(suffix))


def summarize_gate(probes):
    assert len(probes)==2
    for i,r in enumerate(probes):
        assert r["ids"] and r["text"] == ("The red box holds a pear. It holds a","Four plus six equals")[i]
    return all(r["ref_top"]==r["manual_top"] and 0<=r["relative_error"]<=.001 and r["noop_max"]==0
        and r["state_norm"]>0 and abs(r["injected"]/r["state_norm"]-.001)<=.00001
        and r["finite_distance"]>0 and r["tangent_distance"]>0
        and abs(r["tangent_distance"]/r["finite_distance"]-1)<=.10 for r in probes)


def check_answers(rec,prefix,ad,native,horizon):
    if ad in ORIGINAL:
        depth,source=ORIGINAL[ad]
        return dict(status="observed",depth=depth,source=source)
    keys=rec.paths(prefix+"answers/")
    assert keys
    per_depth={}
    baseline=None
    depth=None
    for d,key in enumerate(keys,native):
        assert key.endswith(f"/d{d:02d}.json") and d<=horizon
        assert depth is None
        rows=rec.obj(key)
        assert len(rows)==20 and {r["id"] for r in rows}==set(PROMPTS)
        correct=set()
        for r in rows:
            assert len(r["tokens"]) in range(1,9) and r["depth"]==d
            assert r["stop"] in ("eos","newline","limit")
            if r["stop"]=="limit": assert len(r["tokens"])==8
            label=classify(r["id"],r["text"])[0]
            assert r["label"]==label
            if label=="correct":
                correct.add(r["id"])
        if d==native: baseline=correct
        retained=baseline & correct
        per_depth[str(d)]={"correct":len(correct),"retained":len(retained)}
        if baseline and d>native and 2*len(retained)<=len(baseline):
            depth=d
    assert depth is not None or not baseline or d==horizon
    return dict(status="observed" if depth else ("right-censored" if baseline else "undefined"),
                depth=depth,source="00zi, at most half of native-correct retained",
                native_correct=sorted(baseline),scores=per_depth)


def timing(c,b,horizon):
    if b["status"]=="undefined": return "unresolved"
    if c is not None and b["depth"] is not None:
        return "hit" if abs(b["depth"]-c)<=2 else "miss"
    event = c if c is not None else b["depth"]
    return "miss" if event is not None and event+2<=horizon else "unresolved"


def curves(rec,prefix,bank,horizon):
    ids=[r["id"] for r in bank]
    def collect(folder,selected,field):
        rows=[r for k in rec.paths(prefix+folder+"/") for r in rec.obj(k)]
        indexed={r["id"]:r for r in rows}
        names=[ids[i] for i in selected]
        assert len(indexed)==len(rows)==len(names) and set(indexed)==set(names)
        values=[]
        for i in selected:
            row=indexed[ids[i]]
            assert row["seed"]==51000+i and row["state_norm"]>0 and row["injection"]>0
            assert abs(row["injection"]/row["state_norm"]-.001)<=.00001
            v=np.asarray(row[field],np.float64)
            assert v.shape==(horizon,) and np.isfinite(v).all()
            if field=="distances":
                assert (v>=0).all() and v[0]==row["injection"]
                v=v/v[0]
            else:
                assert v[0]==0
            values.append(v)
        return np.array(values)
    fd=collect("finite",range(100),"distances")
    log_jvp=collect("jvp",range(0,100,10),"log_multipliers").cumsum(axis=1)
    with np.errstate(divide="ignore"):
        log_fd=np.log(fd)
    gm=np.exp(log_fd.mean(axis=0))
    rng=np.random.default_rng(51017)
    draws=rng.integers(100,size=(2000,100))
    boot=np.exp(log_fd[draws].mean(axis=1))
    lo,hi=np.percentile(boot,[2.5,97.5],axis=0)
    same=np.exp(log_fd[::10].mean(axis=0))
    jvp=np.exp(log_jvp.mean(axis=0))
    first=lambda a: next((i+1 for i,x in enumerate(a) if i>0 and x>1),None)
    return dict(geomean=gm.tolist(),low=lo.tolist(),high=hi.tolist(),
                finite_same_ten=same.tolist(),jvp_ten=jvp.tolist(),
                crossing=first(gm),jvp_crossing=first(jvp),same_ten_crossing=first(same),
                jvp_rate=float(log_jvp[:,-1].mean()/(horizon-1)),
                zero_distances=(fd==0).sum(axis=0).tolist(),
                finite_minus_jvp_at_horizon=float(same[-1]-jvp[-1]))


def rebuild(source):
    rec=Records(source)
    assert sha256(rec.read("prompts.jsonl")).hexdigest()==PROMPT_HASH
    assert sha256(rec.read("models.json")).hexdigest()==MODEL_HASH
    bank=[json.loads(s) for s in rec.read("prompts.jsonl").splitlines()]
    assert len(bank)==len({r["text"] for r in bank})==len({r["id"] for r in bank})==100
    anchors=rec.obj("raw/archived-breaks.json")
    france=anchors["ouro"]["evidence"]
    assert all(france[str(t)]==" Paris" for t in range(4,23)) and france["23"]==" the"
    france=anchors["regular"]["evidence"]
    assert france["1"].lstrip().startswith("Paris") and france["8"].lstrip().startswith("Nice")
    calls=anchors["nanbeige"]["evidence"]
    assert calls["2"]["exact"]==150 and calls["3"]=={"total":384,"valid_json":0,"exact":0}
    models={}
    for name,spec in rec.obj("models.json").items():
        prefix=f"raw/{name}/"
        horizon=4 if name in ("dory","nanbeige") else 64
        tokens=rec.obj(prefix+"tokens.json")
        assert set(tokens)=={r["id"] for r in bank} and all(tokens.values())
        gate=rec.obj(prefix+"gate.json")
        assert gate["passed"]==summarize_gate(gate["probes"])
        receipts=[rec.obj(k) for k in rec.paths(prefix+"receipt-")]
        assert receipts and all(r["model_spec"]==spec and r["device"]=="mps" and
            r["dtype"]=="float32" and r["prompt_sha256"]==PROMPT_HASH for r in receipts)
        model=models[name]=dict(spec=spec,horizon=horizon,gate_passed=gate["passed"],
            max_gate_logit_error=max(r["relative_error"] for r in gate["probes"]),
            elapsed_s=sum(r["elapsed_s"] for r in receipts),
            peak_metal_bytes=max(r["peak_metal_bytes"] for r in receipts),
            peak_rss_bytes=max(r["peak_rss_bytes"] for r in receipts))
        if not gate["passed"]:
            assert not rec.paths(prefix+"finite/") and not rec.paths(prefix+"jvp/")
            model["outcome"]="unresolved"
            continue
        assert any(r["stage"]=="growth" and r["succeeded"] for r in receipts)
        if name not in ORIGINAL:
            assert any(r["stage"]=="break" and r["succeeded"] for r in receipts)
        curve=curves(rec,prefix,bank,horizon)
        b=check_answers(rec,prefix,name,spec["native_depth"],horizon)
        model.update(curve=curve,answer_break=b,outcome=timing(curve["crossing"],b,horizon))
    counts={k:sum(v["outcome"]==k for v in models.values()) for k in ("hit","miss","unresolved")}
    verdict="inconclusive" if counts["hit"]+counts["miss"]<6 else (
        "supported" if counts["hit"]>counts["miss"] else "refuted")
    return dict(prompt_sha256=PROMPT_HASH,n_prompts=100,n_jvp=10,window=2,
                counts=counts,verdict=verdict,models=models)


def verify_decoding(source, cache):
    """Decode every scored token sequence with the exact cached tokenizer."""
    from tokenizers import Tokenizer
    rec=Records(source)
    counts={}
    for name,spec in rec.obj("models.json").items():
        keys=rec.paths(f"raw/{name}/answers/")
        if not keys:
            continue
        tok_spec=spec.get("tokenizer",spec)
        folder=cache/("models--"+tok_spec["repo"].replace("/","--"))/"snapshots"/tok_spec["revision"]
        tokenizer=Tokenizer.from_file(str(folder/"tokenizer.json"))
        input_ids=rec.obj(f"raw/{name}/tokens.json")
        for pid,q in PROMPTS.items():
            assert input_ids[pid]==tokenizer.encode(q["text"],add_special_tokens=False).ids
        count=0
        for k in keys:
            for r in rec.obj(k):
                generated=r["tokens"][:-1] if r["stop"]=="eos" else r["tokens"]
                text=tokenizer.decode(generated,skip_special_tokens=False)
                expected=text.partition("\n")[0]
                assert expected==r["text"], (name,k,r["id"],expected,r["text"])
                assert ("\n" in text)==(r["stop"]=="newline")
                count+=1
        counts[name]=count
    return counts


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("source",help="Results ZIP or unpacked experiment directory")
    parser.add_argument("output",type=Path)
    parser.add_argument("--token-cache",type=Path,help="also independently decode completions from pinned Hub snapshots")
    args=parser.parse_args()
    if args.token_cache:
        print(json.dumps(verify_decoding(args.source,args.token_cache),sort_keys=True))
    args.output.write_text(json.dumps(rebuild(args.source),indent=2,allow_nan=False)+"\n")
