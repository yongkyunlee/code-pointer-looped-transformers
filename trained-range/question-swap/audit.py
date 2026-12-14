"""Rebuild the measurements from the raw ZIP (or the experiment directory)."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
import warnings
from zipfile import ZipFile
import numpy as np

BASE=Path(__file__).resolve().parent
MODELS=("huginn","llama4","llama32","parcae","ouro","regular")
DEPTH=dict(huginn=32,llama4=4,llama32=32,parcae=8,ouro=4,regular=16)
RS=(2,4,8,16,32)
CONDS=("donor_last","donor_all","noise_last","noise_all","initial_last","initial_all")
WIPES=(4,8,16)
HASHES=dict(pairs="b322c50d5efa8ff8bd873721fd92970a7273298e56519b3dac6ced0afb3a5f0b",
            prompts="5451937b0f91a69db4b19659d4bc9adb0dc7a2b536700a189be7af02d738f71a")

class Evidence:
    def __init__(self,path):
        self.path=path
        self.z=ZipFile(path) if path.is_file() else None
        self.names=set(self.z.namelist()) if self.z else {str(p.relative_to(path)) for p in (path/"raw").rglob("*.json")}
    def raw(self,name):
        return self.z.read(name) if self.z else (self.path/name).read_bytes()
    def json(self,name):
        return json.loads(self.raw(name))
    def manifest(self,name):
        data=self.raw(("source/" if self.z else "")+name+".jsonl")
        assert sha256(data).hexdigest()==HASHES[name]
        return [json.loads(r) for r in data.splitlines()]
    def shards(self,folder,prefix):
        names=sorted(n for n in self.names if n.startswith(folder+prefix) and n.endswith(".json") and not n.endswith("-screen.json"))
        return [r for n in names for r in self.json(n)]

def latency(top,target):
    if top[-1]!=target:return None
    return next((i+1 for i in reversed(range(len(top))) if top[i]!=target),0)

def finite_number(v):
    return float(v) if np.isfinite(v) else None

def slopes(array,draws=None):
    # Centered log2(r) is [-2,-1,0,1,2]. Each fit uses all five medians.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        if draws is None:
            return float(np.nanmedian(array,axis=0) @ np.arange(-2,3)/10)
        return np.concatenate([np.nanmedian(array[chunk],axis=1) @ np.arange(-2,3)/10
                               for chunk in np.array_split(draws,40)])

def slope_report(mat,peer=None):
    n=len(mat)
    if not n:return dict(pairs=0,estimate=None,ci95=None,defined_replicates=0)
    gen=np.random.default_rng(20261125)
    draws=gen.integers(0,n,size=(10000,n))
    estimate=slopes(mat)
    boot=slopes(mat,draws)
    if peer is not None:
        estimate-=slopes(peer)
        boot-=slopes(peer,draws)
    boot=boot[np.isfinite(boot)]
    return dict(pairs=n,estimate=finite_number(estimate),
                ci95=np.percentile(boot,[2.5,97.5]).tolist() if len(boot) else None,defined_replicates=len(boot))

def p1(e,name,pairs):
    folder="raw/"+name+"/"
    data=e.json(folder+"p1-screen.json")
    tokens=e.json(folder+"tokens.json")["pairs"]
    groups=defaultdict(dict)
    by_id={p["id"]:p for p in pairs}
    for row in data:
        assert row["id"] in by_id and row["side"] not in groups[row["id"]]
        assert row["seed"]==by_id[row["id"]]["seed"]
        archived=tokens[row["id"]][row["side"]]
        assert archived=={k:row[k] for k in ("ids","gold")}
        groups[row["id"]][row["side"]]=row
    assert len(data)==600 and len(groups)==200
    ok=lambda row:row["top"][str(DEPTH[name])]==row["gold"]
    for v in groups.values():
        assert set(v)=={"old","new","control"} and len(v["old"]["ids"])==len(v["new"]["ids"])==len(v["control"]["ids"])
        assert sum(x!=y for x,y in zip(v["old"]["ids"],v["new"]["ids"]))==1
        assert v["control"]["ids"]!=v["old"]["ids"] and v["control"]["gold"]==v["old"]["gold"]
    eligible={k for k,v in groups.items() if ok(v["old"]) and ok(v["new"])}
    rows=e.shards(folder,"p1-")
    assert len(rows)==len(eligible) and {v["id"] for v in rows}==eligible
    measurements={}
    cells={r:defaultdict(list) for r in RS}
    display_out={}
    display=groups["capital-000"]
    for k in ("old","new"):
        display_out[k]={key:display[k][key] for key in ("gold","top")}
    clean_replay_mismatches=Counter()
    byfamily=Counter()
    for row in rows:
        pid=row["id"]
        sides=groups[pid]
        byfamily[by_id[pid]["family"]]+=1
        assert len(row["old_clean"])==len(row["new_clean"])==len(row["zero"])==65 and row["new_clean"]==row["zero"]
        assert {int(k) for k in row["swaps"]}==set(RS)
        for side in ("old","new"):
            clean_replay_mismatches[side]+=row[side+"_clean"][DEPTH[name]]!=sides[side]["top"][str(DEPTH[name])]
        if pid=="capital-000":
            curve=np.asarray(row["paris_tokyo"])
            assert curve.shape==(65,2) and np.isfinite(curve).all() and (curve>=0).all() and (curve.sum(1)<=1.00001).all()
            display_out["probabilities"]=curve.tolist()
        values=[]
        for r in RS:
            swaps=row["swaps"][str(r)]
            cell=cells[r]
            cell["old_first_at_swap"].append(row["old_clean"][r]==sides["old"]["gold"])
            assert all(len(v)==65-r for v in swaps.values())
            assert swaps["identical"]==row["old_clean"][r:]
            for key in ("new","control","identical"):
                target=sides["new" if key=="new" else "old"]["gold"]
                top=[row["old_clean"][r],*swaps[key][1:]]
                lag=latency(top,target)
                cell[key].append(lag)
                if key=="new":
                    values.append(float("nan") if lag is None else lag)
                    cell["never_led"].append(target not in top)
                if key=="control" and ok(sides["control"]):cell["control_clean_correct"].append(lag)
        measurements[pid]=values
    def count(values):
        observed=[v for v in values if v is not None]
        return dict(n=len(values),switched=len(observed),no_stable_switch=len(values)-len(observed),
                    median=float(np.median(observed)) if observed else None,zero_latency=observed.count(0),
                    within_one_loop=sum(v<=1 for v in observed))
    report=dict(status="measured",eligible=len(eligible),screened=200,by_family=dict(byfamily),
                slope=slope_report(np.array(list(measurements.values()))),by_swap={},
                display=display_out,clean_replay_mismatches=dict(clean_replay_mismatches))
    for r,cell in cells.items():
        report["by_swap"][str(r)]={k:count(cell[k]) for k in ("new","control","identical","control_clean_correct")}
        report["by_swap"][str(r)]["never_led"]=sum(cell["never_led"])
        report["by_swap"][str(r)]["old_first_at_swap"]=sum(cell["old_first_at_swap"])
    return report,measurements

def p2(e,name,prompts):
    folder="raw/"+name+"/"
    gate=e.json(folder+"p2-screen.json")
    tokens=e.json(folder+"tokens.json")["prompts"]
    rows=gate["tested"]
    selected=gate["selected"]
    for row,p in zip(rows,prompts):
        assert row["id"]==p["id"] and row["seed"]==p["seed"]
        assert tokens[p["id"]]=={k:row[k] for k in ("ids","gold")}
    assert len(rows)==len({r["id"] for r in rows}) and selected==[r["id"] for r in rows if r["gold"] in r["top"].values() and "donor" in r][:300]
    if len(selected)<300:
        assert len(rows)==len(prompts)
        return dict(status="stopped at eligibility",screened=len(rows),eligible=len(selected))
    records=e.shards(folder,"p2-len-")
    assert len(records)==len(selected)==300 and {r["id"] for r in records}==set(selected)
    by_id={r["id"]:r for r in rows}
    by_text={r["id"]:r for r in prompts}
    depths=(8,) if name=="regular" else WIPES
    horizon=8 if name=="regular" else 24
    counts={}
    recipient_traces={r["id"]:r["clean"] for r in records}
    carry_checks=defaultdict(Counter)
    clean_replay_mismatches=Counter()
    strata=Counter()
    for row in records:
        item=by_id[row["id"]]
        donor=row["donor"]
        assert item["donor"]==donor and donor!=row["id"] and by_text[donor]["answer"]!=by_text[row["id"]]["answer"]
        assert len(tokens[donor]["ids"])==len(item["ids"]) and tokens[donor]["gold"]!=item["gold"]
        for depth,top in item["top"].items():
            clean_replay_mismatches[depth]+=row["clean"][int(depth)]!=top
        gold=item["gold"]
        group="native_correct" if item["top"][str(DEPTH[name])]==gold else "higher_only"
        strata[group]+=1
        assert len(row["clean"])==max(depths)+horizon+1
        assert set(row["wipes"])=={str(d) for d in depths}
        for d in depths:
            curves=row["wipes"][str(d)]
            assert set(curves)==set(CONDS)|{"noise_seed"}
            assert curves["noise_seed"]==int(sha256(("M1-state/noise/"+name+"/"+row["id"]+"/"+str(d)).encode()).hexdigest()[:8],16)%(2**31-1)
            if name in ("regular","ouro") and donor in recipient_traces:
                expected=recipient_traces[donor][d:d+horizon+1]
                stats=carry_checks["transplant_vs_clean_donor"]
                stats["boundaries"]+=len(expected)
                stats["matched"]+=sum(x==y for x,y in zip(curves["donor_all"],expected))
            if name=="ouro":
                expected=row["clean"][:horizon+1]
                stats=carry_checks["full_restart_vs_clean_recipient"]
                stats["boundaries"]+=len(expected)
                stats["matched"]+=sum(x==y for x,y in zip(curves["initial_all"],expected))
            for condition in ("clean",*CONDS):
                curve=curves[condition] if condition!="clean" else row["clean"][d:d+horizon+1]
                assert len(curve)==horizon+1
                hit=np.array(curve)==gold
                for stratum in ("all",group):
                    key=(stratum,d,condition)
                    if key not in counts:counts[key]=[np.zeros(horizon+1,dtype=int) for _ in range(3)]
                    counts[key][0]+=hit
                    counts[key][1]+=np.maximum.accumulate(hit)
                    counts[key][2]+=np.maximum.accumulate(hit) & ~hit[0]
    summary=dict(status="measured",screened=len(rows),eligible=300,carry_checks=dict(carry_checks),clean_replay_mismatches=dict(clean_replay_mismatches),strata={g:strata[g] for g in ("native_correct","higher_only")},by_wipe={})
    for (group,d,c),(current,ever,after_loss) in counts.items():
        summary["by_wipe"].setdefault(str(d),{}).setdefault(c,{})[group]=dict(
            n=300 if group=="all" else strata[group],correct=current.tolist(),
            ever_correct=ever.tolist(),restored_among_immediate_losses=after_loss.tolist())
    return summary

def rebuild(path):
    e=Evidence(path)
    if e.z:
        manifest=e.json("manifest.json")
        assert set(manifest)==e.names-{"manifest.json"} and len(e.names)==len(e.z.namelist())
        assert all(sha256(e.raw(k)).hexdigest()==v for k,v in manifest.items())
    pairs=e.manifest("pairs")
    prompts=e.manifest("prompts")
    assert len(pairs)==200 and len(prompts)==2057
    summary=dict(preregistration="6830c65c5d1b9253aa42843988080e90d203e578",hashes=HASHES,models={})
    env=e.json("raw/environment.json")
    assert env["m0_ready"]==["exp/mac-setup","2d3af489b4a53b5ebb9aca6e0a3da315a8332e1a"]
    summary["hardware"]=env["hardware"]
    summary["model_code_sha256"]=env["model_code_sha256"]
    pins=e.json(("source/" if e.z else "")+"models.json")
    all_measurements={}
    for name in MODELS:
        f="raw/"+name+"/"
        tokens=e.json(f+"tokens.json")
        assert set(tokens["pairs"])=={p["id"] for p in pairs}
        assert set(tokens["prompts"])=={p["id"] for p in prompts}
        for item in tokens["pairs"].values():
            a,b,c=[item[k]["ids"] for k in ("old","new","control")]
            assert len(a)==len(b)==len(c) and a!=c and sum(x!=y for x,y in zip(a,b))==1
            assert item["new"]["gold"]!=item["old"]["gold"]==item["control"]["gold"]
        result=dict(parity=e.json(f+"parity.json"),receipts={})
        for k in ("gate","measure","parcae-p2"):
            if f+k+"-receipt.json" in e.names:result["receipts"][k]=e.json(f+k+"-receipt.json")
        expected_stages={"gate","parcae-p2"} if name=="parcae" else {"gate","measure"}
        assert set(result["receipts"])==expected_stages
        for stage,receipt in result["receipts"].items():
            assert receipt["pin"]==pins[name] and receipt["dtype"]==("torch.float32" if name in ("llama4","llama32") else "torch.float16")
            assert receipt["peak_driver_bytes"]>0 and receipt["peak_rss_bytes"]>0 and receipt["seconds"]>0
            assert receipt["completed"]==(name!="parcae" or stage!="gate")
        assert result["parity"]["native_pass"] and result["parity"]["controls_pass"]
        if f+"diagnosis.json" in e.names:
            problem=e.json(f+"diagnosis.json")
            assert all(not r["native_one_finite"] and not r["manual_one_finite"] for r in problem["rows"])
            result["p1"]=dict(status="stopped at finite-logit gate",failure=problem)
        elif name not in ("ouro","regular"):
            result["p1"],all_measurements[name]=p1(e,name,pairs)
        if f+"p2-failure.json" in e.names:
            problem=e.json(f+"p2-failure.json")
            assert any(r["native_single_nonfinite"] for r in problem["failed"])
            result["p2"]=dict(status="stopped at finite-logit gate",failure=problem)
        else:result["p2"]=p2(e,name,prompts)
        summary["models"][name]=result
    x,y=all_measurements["llama4"],all_measurements["llama32"]
    shared=sorted(x.keys()&y.keys())
    summary["sibling_contrast"]=slope_report(np.array([x[i] for i in shared]),np.array([y[i] for i in shared]))
    return summary

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("evidence",type=Path,nargs="?",default=BASE/"question-swap-results.zip")
    p.add_argument("--out",type=Path,default=BASE/"summary.json")
    args=p.parse_args()
    args.out.write_text(json.dumps(rebuild(args.evidence),indent=2,sort_keys=True,allow_nan=False)+"\n")
