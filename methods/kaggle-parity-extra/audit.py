"""Rebuild K6's M0-format parity cells from frozen inputs and paired device evidence."""
import argparse
from collections import Counter
import io
import json
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np

HERE=Path(__file__).resolve().parent
# Full digest is checked before using either raw tree or packed evidence.
HASH="c82e1b5d50c5b87241f9217d43f67ea8febb8f8ce1193ef8b55fb6fdfa844467"


class Evidence:
    def __init__(self, path):
        self.path=path
        self.zip=ZipFile(path) if path.is_file() else None

    def has(self,name):
        return name in self.zip.NameToInfo if self.zip else (self.path/name).is_file()

    def read(self,name):
        return self.zip.read(name) if self.zip else (self.path/name).read_bytes()

    def logits(self, name):
        if self.has(name):
            return np.load(io.BytesIO(self.read(name)),allow_pickle=False)
        planes=np.load(io.BytesIO(self.read(name[:-4]+".planes.npy")),allow_pickle=False)
        assert planes.dtype==np.uint8 and planes.ndim==2 and planes.shape[0]==4
        return np.ascontiguousarray(planes.T).view("<f4").ravel()

    def json(self,name):
        return json.loads(self.read(name))


def get_rows(ev,backend,name,cases,spec,refs,seeds=False):
    prefix=f"raw/{backend}/{name}"+("-seeds" if seeds else "")
    receipt=ev.json(prefix+"/receipt.json") if ev.has(prefix+"/receipt.json") else {}
    rows={}
    bank={}
    if backend=="mac" and not seeds and name in ("huginn","parcae") and ev.has(prefix+"/rows.jsonl"):
        with np.load(io.BytesIO(ev.read("states/"+name+".npz")),allow_pickle=False) as packed:
            bank={k:packed[k] for k in packed}
    if ev.has(prefix+"/rows.jsonl"):
        for line in ev.read(prefix+"/rows.jsonl").splitlines():
            row=json.loads(line)
            key=row["id"]
            case,offset=(key.split("@") if seeds else (key,0))
            frozen=cases[case]
            assert key not in rows and row["seed"]==frozen["seed"]+int(offset)
            assert all(row[k]==frozen[k] for k in ("text","group","style"))
            inputs=row["input_ids"]
            assert inputs and refs.get(name+"/"+case,{}).get("input_ids",inputs)==inputs
            vector=ev.logits(f"{prefix}/logits/{key}.npy")
            assert vector.ndim==1 and vector.dtype==np.float32 and np.isfinite(vector).all()
            expected_vocab={"huginn":65536,"nanbeige":166144,"parcae":32768,"dory":131072}
            assert vector.size==expected_vocab[name],(name,vector.size)
            ids=row["ids"]
            assert 1<=len(ids)<=8 and all(0<=n<vector.size for n in ids) and int(vector.argmax())==ids[0]
            if name in ("huginn","parcae"):
                assert len(row["state_sha256"])==len(ids) and all(len(v)==64 for v in row["state_sha256"])
                if bank:
                    for step,digest in enumerate(row["state_sha256"]):
                        width=len(inputs)+step
                        shape=width if row["group"].startswith("M0") else 512
                        a=bank[f"s{row['seed']}-n{shape}"][:,:width]
                        assert a.dtype==np.float32 and sha256(a.tobytes()).hexdigest()==digest
            else:
                assert not row["state_sha256"]
            if receipt:
                eos=receipt.get("tokenizer_eos")
                assert eos not in ids[:-1]
                if seeds:
                    assert len(ids)==1 and int(offset) in range(8)
                elif ids[-1]==eos:
                    assert row["stop"]=="eos"
                else:
                    assert len(ids)==8 and row["stop"]=="limit"
            rows[key]=row
    if receipt.get("status")=="complete":
        assert receipt["dtype"]=="float32" and receipt["model"]==name and receipt["device"]==backend
        assert receipt["native_depth"]==spec["native_depth"] and receipt["revision"]==spec["revision"]
        assert receipt["prompt_sha256"]==HASH
        placement=set(receipt["parameters_by_device"])
        allowed = {"mps", "mps:0"} if backend=="mac" else {"cuda:0","cuda:1"}
        assert placement and placement <= allowed
        assert len(rows)==len(cases)*(8 if seeds else 1)
    return rows,receipt


def historical(name,rows,refs):
    out={}
    def record(k,r,expected,actual):
        cell=out.setdefault(k,dict(observed=0,matches=0,mismatches=[]))
        cell["observed"]+=1
        cell["matches"]+=int(expected==actual)
        if expected!=actual:
            cell["mismatches"].append(dict(id=r["id"],archive=expected,device=actual))
    for r in rows.values():
        ref=refs.get(name+"/"+r["id"],{})
        if ref.get("kind") in ("top1","complete"):
            a=ref["ids"]
            record(ref["source"]+" "+ref["kind"],r,a,r["ids"][:1] if ref["kind"]=="top1" else r["ids"])
        if "m5" in ref:
            arch=ref["m5"]
            # M5 saves the newline token that terminated its shorter decode.
            k="M5 "+("clean" if r["group"]=="M5 clean" else "overlapping text")
            ids=r["ids"][:len(arch["ids"])] if arch["stop"]=="newline" else r["ids"]
            record(k,r,arch["ids"],ids)
    return out


def cell(ev,name,spec,cases,mac,gpu,refs):
    ids=[key for key in cases if key in mac and key in gpu]
    matches=0
    mismatches=[]
    maximum=None
    replay_failures=[]
    unmatched_states=[]
    for key in ids:
        a,b=mac[key],gpu[key]
        assert a["input_ids"]==b["input_ids"] and a["seed"]==b["seed"]
        if name in ("huginn","parcae"):
            n=min(len(a["ids"]),len(b["ids"]))
            if a["state_sha256"][:n] != b["state_sha256"][:n]:
                unmatched_states.append(key)
        ref=refs.get(name+"/"+key,{})
        reference=ref["ids"] if ref.get("kind")=="complete" else a["ids"]
        if reference!=a["ids"]:
            replay_failures.append(key)
        if reference==b["ids"]:
            matches+=1
        else:
            mismatches.append(dict(id=key,mac=reference,kaggle=b["ids"]))
        scores=[ev.logits(f"raw/{machine}/{name}/logits/{key}.npy")
                for machine in ("mac","kaggle")]
        assert scores[0].shape==scores[1].shape
        delta=np.abs(scores[0].astype(np.float64)-scores[1])
        index=int(delta.argmax())
        if maximum is None or maximum["absolute_difference"]<delta[index]:
            maximum=dict(absolute_difference=float(delta[index]),id=key,index=index,
                         mac=float(scores[0][index]),kaggle=float(scores[1][index]))
    full=len(ids)==len(cases)
    fraction=matches/len(ids) if ids else None
    return dict(arm="native",depth=spec["native_depth"],metric="greedy_ids",expected=len(cases),observed=len(ids),
                matches=matches if ids else None,fraction=fraction,passed=(fraction>=.95 and not replay_failures) if full and not unmatched_states else None,
                numeric_measure="full_vocabulary_first_next_token_logits",maximum=maximum,
                mismatches=[r["id"] for r in mismatches],mismatch_tokens=mismatches,mac_replay_failures=replay_failures,unmatched_states=unmatched_states)


def verify_allocation(ev, usage):
    versions = usage["versions"]
    assert versions and len({v["version"] for v in versions}) == len(versions)
    chosen = {}
    total_seconds = 0
    total_device_seconds = 0
    for entry in versions:
        attempt = f"raw/kaggle-versions/v{entry['version']}"
        run = ev.json(f"{attempt}/run.json")
        assert all(value == run[key] for key, value in entry.items())
        assert run["cards"] == usage["cards"] == ["Tesla T4", "Tesla T4"]
        assert 0 < run["seconds"] <= run["version_seconds"]
        for name, digest in run["source_sha256"].items():
            saved = f"{attempt}/{name}" if name.endswith(".py") else name
            assert sha256(ev.read(saved)).hexdigest() == digest, saved
        for model, status in run["workers"].items():
            assert ev.has(f"{attempt}/logs/{model}.log")
            if status == "complete":
                assert model not in chosen
                chosen[model] = entry["version"]
                assert ev.json(f"raw/kaggle/{model}/receipt.json")["status"] == "complete"
        total_seconds += run["version_seconds"]
        total_device_seconds += len(run["cards"]) * run["version_seconds"]
    assert usage["selected_version"] == chosen
    assert usage["seconds"] == total_seconds
    assert usage["notebook_hours"] == total_seconds / 3600
    assert usage["device_hours"] == total_device_seconds / 3600


def audit(ev):
    assert sha256(ev.read("prompts.json")).hexdigest()==HASH
    panel=ev.json("prompts.json")
    specs=ev.json("models.json")
    refs=ev.json("archive-references.json")
    smoke=ev.json("m0-local-smoke.json")
    usage=ev.json("raw/kaggle-run.json") if ev.has("raw/kaggle-run.json") else None
    if usage:
        verify_allocation(ev, usage)
    parity=dict(substitutions=["M1 retains FP16 top tokens. M5 stops at newline on its archived cloze subset."],
                threshold=.95,runs={},selected_dtype={m:"float32" for m in specs},archived_gate_passed=None,local_smoke=smoke)
    cli=ev.json("raw/cli-preflight.json") if ev.has("raw/cli-preflight.json") else None
    summary=dict(prompt_sha256=HASH,models={},kaggle_run=usage,kaggle_cli=cli)
    for name,spec in specs.items():
        cases={r["id"]:r for r in panel[name]}
        assert len(cases)==len(panel[name])
        mac,mrec=get_rows(ev,"mac",name,cases,spec,refs)
        gpu,krec=get_rows(ev,"kaggle",name,cases,spec,refs)
        primary=cell(ev,name,spec,cases,mac,gpu,refs)
        primary["source"]="all registered prompts"
        cells=[primary]
        for group in dict.fromkeys(r["group"] for r in cases.values()):
            subset={k:r for k,r in cases.items() if r["group"]==group}
            cells.append(dict(source=group,**cell(ev,name,spec,subset,mac,gpu,refs)))
        complete=all(r.get("status")=="complete" for r in (mrec,krec))
        passed=primary["passed"] if complete else None
        verdict="passed" if passed else ("failed" if passed is False else "unverified")
        fallback=None
        if name=="huginn" and ev.has("raw/kaggle/huginn-seeds/receipt.json") and ev.has("raw/mac/huginn-seeds/receipt.json"):
            a,ar=get_rows(ev,"mac",name,cases,spec,refs,True)
            b,br=get_rows(ev,"kaggle",name,cases,spec,refs,True)
            if ar.get("status")==br.get("status")=="complete":
                hist={}
                for key in cases:
                    left,right=(Counter(rows[f"{key}@{i}"]["ids"][0] for i in range(8)) for rows in (a,b))
                    hist[key]=dict(mac=dict(left),kaggle=dict(right),overlap=sum((left&right).values())/8)
                overlap=sum(x["overlap"] for x in hist.values())/len(hist)
                fallback=dict(overlap=overlap,histograms=hist)
                if passed is None:
                    verdict="matched in distribution only" if overlap>=.95 else "failed distribution comparison"
        hist={machine:historical(name,rows,refs) for machine,rows in (("mac",mac),("kaggle",gpu))}
        errors=[f"{machine} worker error" for machine,r in (("mac",mrec),("kaggle",krec)) if r.get("status")=="error"]
        receipt=dict(kind="receipt",status="complete" if complete else "incomplete",model=name,revision=spec["revision"],
                     dtype="float32",device="Mac MPS and Kaggle T4",mac=mrec or None,kaggle=krec or None)
        parity["runs"][name]={"float32":dict(receipt=receipt,
                          errors=errors,passed=passed,cells=cells,historical=hist,distribution=fallback)}
        if name in smoke:
            smoke[name]["kaggle_status"]=verdict
        summary["models"][name]=dict(verdict=verdict,expected=len(cases),mac=len(mac),kaggle=len(gpu),
                    pairs=primary["observed"],matches=primary["matches"],maximum=primary["maximum"],historical=hist)
    verdicts=[v["verdict"] for v in summary["models"].values()]
    if "failed" in verdicts:
        parity["archived_gate_passed"]=False
    elif all(v=="passed" for v in verdicts):
        parity["archived_gate_passed"]=True
    return parity,summary


def write(path,data):
    path.write_text(json.dumps(data,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("input",type=Path,nargs="?",default=HERE)
    p.add_argument("--out",type=Path,default=HERE)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    for fname,data in zip(("parity.json","summary.json"),audit(Evidence(a.input))):
        write(a.out/fname,data)
