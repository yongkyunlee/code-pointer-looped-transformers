"""Rebuild the parity report and summary from actual MPS outputs and pinned Kaggle ZIPs."""
import argparse
from collections import defaultdict
import json
import math
import re
from pathlib import Path
import tempfile
from zipfile import ZipFile

from reference import ROOT, PINS, grid, native_digits, siblings

DTYPES = ("float16","float32","bfloat16","float16-acc32")
MODELS = ("ouro","qwen","llama4","regular")
SUBSTITUTIONS = [
    "00zm supplies recurrent Llama's native four-pass top-digit comparison on 320 prompts. 00zv has no four-pass greedy completions.",
    "Qwen at 16 plain and damped passes has Mac outputs only. The deepest archived Qwen run used eight passes.",
    "00zi retains top-two logit margins. 00zv and 00zm retain ten digit logits per digit prompt. Full-vocabulary cross-device logit differences are unavailable.",
    "The sibling FP16-acc32 control casts attention inputs to FP32 and casts the result back to FP16, after a fixed-tensor check against CPU math. Direct runs are retained.",
    "MPS uses its own seeded generator for recurrent Llama's initial state. The CUDA archive does not retain initial-state tensors.",
    "After Nanbeige missed the arithmetic raw cloze in both precisions, the user authorized its native chat template on the same three clozes as the release check. Both results remain visible.",
    "Parcae, Dory and Nanbeige use local FP16/FP32 checks and remain unverified against Kaggle.",
]

def cells(name):
    if name in ("ouro","qwen"):
        prompts, ref = grid(name)
        for arm in (["plain","damped"] if name=="qwen" else ["plain"]):
            for d in [1,4,8,16]:
                baseline = {}
                for row in prompts:
                    pid = row["prompt_id"]
                    gen = ref.get((arm,d,pid,"generation"))
                    tr = ref.get((arm,d,pid,"trace"))
                    baseline[pid] = (row["token_ids"],gen["token_ids"] if gen else None,
                                     [tr["margin"]] if tr else [])
                yield ("00zi",arm,d), "margin", baseline
    else:
        prompts, ref = siblings(name)
        for d in [1,8,32]:
            baseline = {r["id"]:(ref[d,r["id"]]["input_ids"],ref[d,r["id"]]["generated_ids"],
                                 ref[d,r["id"]]["digit_logits"]) for r in prompts}
            yield ("00zv","plain",d), "digit_logits", baseline
        if name=="llama4":
            yield ("00zm","plain",4),"digit_logits",{r["id"]:(r["input_ids"],None,r["digit_logits"])
                                                      for r in native_digits()}

def analyze(path,name,precision):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    receipts = [r for r in rows if r["kind"]=="receipt"]
    receipt = receipts[0] if receipts else {}
    assert len(receipts)<=1 and (not receipt or (receipt["revision"],receipt["dtype"])==(PINS[name]["revision"],precision))
    actual = defaultdict(dict)
    for r in rows:
        if r["kind"] not in ("completion","digit"):
            continue
        key = (r["source"],r["arm"],r["depth"])
        assert r["id"] not in actual[key]
        actual[key][r["id"]]=r
    results=[]
    for key, metric, base in cells(name):
        source,arm,d=key
        observed=actual.pop(key,{})
        assert set(observed)<=set(base)
        has_ref = source!="00zi" or name!="qwen" or d!=16
        matches=0
        worst=None
        mismatches=[]
        for pid,r in observed.items():
            ids, gold, nums=base[pid]
            assert ids==r["input_ids"]
            values = r["digit_logits"] if metric=="digit_logits" else [r["margin"]]
            if has_ref:
                for index,(x,y) in enumerate(zip(values,nums,strict=True)):
                    delta=abs(x-y)
                    assert math.isfinite(delta)
                    if worst is None or delta>worst["absolute_difference"]:
                        worst=dict(absolute_difference=delta,id=pid,index=index,mac=x,kaggle=y)
                if source=="00zm":
                    equal=max(range(10),key=values.__getitem__)==max(range(10),key=nums.__getitem__)
                else:
                    equal=r["generated_ids"]==gold
                matches+=equal
                if not equal: mismatches.append(pid)
        complete=set(observed)==set(base)
        results.append(dict(source=source,arm=arm,depth=d,metric="top_digit" if source=="00zm" else "greedy_ids",
                            expected=len(base),observed=len(observed),matches=matches if has_ref else None,
                            fraction=matches/len(base) if has_ref and complete else None,
                            passed=complete and matches*100>=95*len(base) if has_ref else None,
                            numeric_measure=metric,maximum=worst,mismatches=mismatches))
    assert not actual
    if name=="qwen" and receipt.get("status")=="complete":
        depth_one={a:{r["id"]:r["generated_ids"] for r in rows if r.get("depth")==1 and r.get("arm")==a}
                   for a in ("plain","damped")}
        assert depth_one["plain"]==depth_one["damped"]
    complete=receipt.get("status")=="complete" and all(c["observed"]==c["expected"] for c in results)
    return dict(receipt=receipt,errors=[r["error"] for r in rows if r["kind"]=="error"],
                passed=complete and all(c["passed"] is not False for c in results),cells=results)

def build(raw):
    runs={}
    selected={}
    for name in MODELS:
        runs[name]={}
        for dtype in DTYPES:
            path=raw/f"{name}-{dtype}.jsonl"
            if path.exists():
                runs[name][dtype]=analyze(path,name,dtype)
        selected[name]=next((d for d in DTYPES if runs[name].get(d,{}).get("passed")),None)
    def local_check(name,mode):
        pair={d:json.loads((raw/f"{mode}-{name}-{d}.json").read_text()) for d in DTYPES[:2]
              if (raw/f"{mode}-{name}-{d}.json").exists()}
        passed=False
        agreement=[]
        answers={"The capital of France is":"paris","The opposite of hot is":"cold","Two plus two equals":"(four|4)"}
        if len(pair)==2 and all(v.get("status")=="complete" for v in pair.values()):
            assert all(v["revision"]==PINS[name]["revision"] and v["mode"]==mode for v in pair.values())
            assert [r["prompt"] for r in pair["float16"]["prompts"]]==list(answers)
            for left,right in zip(pair["float16"]["prompts"],pair["float32"]["prompts"],strict=True):
                assert left["prompt"]==right["prompt"] and left["input_ids"]==right["input_ids"]
                matches=[]
                for row in (left,right):
                    sensible=bool(re.match(r"""^[\s"'“]*(?:"""+answers[row["prompt"]]+r")\b",row["text"],re.I))
                    assert sensible==row["sensible"]
                    matches.append(sensible)
                agreement.append(dict(prompt=left["prompt"],first_token=left["ids"][0]==right["ids"][0],
                                      exact_tokens=left["ids"]==right["ids"],leading_answer=all(matches)))
            passed=all(r["leading_answer"] and r["first_token"] for r in agreement)
        return dict(runs=pair,agreement=agreement,passed=passed)
    smoke={}
    for name in ("parcae","dory","nanbeige"):
        plain=local_check(name,"smoke")
        smoke[name]=dict(kaggle_status="unverified",raw_cloze=plain,passed=plain["passed"])
        if name=="nanbeige":
            chat=local_check(name,"chat")
            smoke[name].update(native_chat=chat,passed=chat["passed"])
    caches={k:json.loads(p.read_text()) for p in sorted(raw.glob("cache-*.json")) for k in [p.stem[6:]]}
    for key,cache in caches.items():
        pin=PINS["parcae"]["tokenizer"] if key=="parcae-tokenizer" else PINS[key]
        assert (cache["repository"],cache["revision"])==(pin["repo"],pin["revision"])
        assert all(f["bytes"]>=0 for f in cache["files"])
        if key!="parcae-tokenizer":
            weights=[f for f in cache["files"] if f["name"].endswith((".safetensors",".bin"))]
            assert weights and all(f["bytes"]>0 and len(f["sha256"])==64 for f in weights)

    cache_complete=set(caches)==set(PINS)|{"parcae-tokenizer"}
    parity=dict(substitutions=SUBSTITUTIONS,threshold=0.95,runs=runs,selected_dtype=selected,
                archived_gate_passed=all(selected.values()),local_smoke=smoke)
    capacity={p.stem[9:]:json.loads(p.read_text()) for p in sorted(raw.glob("capacity-*.json"))}
    for name,row in capacity.items():
        assert row["model"]==name and row["revision"]==PINS[name]["revision"]
        assert row["native_depth"]==PINS[name]["native_depth"]
        if row["status"]=="complete":
            assert len(row["input_ids"])==64 and len(row["generated_ids"])==8
            tps=len(row["generated_ids"])/row["decode_seconds"]
            assert math.isclose(row["tokens_per_second"],tps) and tps>0
            row["tokens_per_second"]=tps
            assert row["elapsed_seconds"]>=row["load_seconds"]>0
            assert row["peak_driver_bytes"]>0 and row["peak_rss_bytes"]>0
            if name.startswith("llama") or name in ("ouro","huginn"):
                back=row["backward"]
                if back["passed"]:
                    assert math.isfinite(back["loss"]) and 0<back["core_gradient_norm"]<float("inf")
    passed=cache_complete and parity["archived_gate_passed"] and all(v["passed"] for v in smoke.values())
    def maximum(metric, selected_only):
        candidates=[]
        for name, attempts in runs.items():
            for dtype, attempt in attempts.items():
                if selected_only and selected[name]!=dtype: continue
                for cell in attempt["cells"]:
                    if cell["numeric_measure"]==metric and cell["maximum"] is not None:
                        candidates.append(dict(model=name,dtype=dtype,source=cell["source"],
                                               arm=cell["arm"],depth=cell["depth"],**cell["maximum"]))
        return max(candidates,key=lambda r:r["absolute_difference"],default=None)

    no_swap=[]
    no_swapouts=[]
    repeats=[json.loads(path.read_text()) for path in sorted(raw.glob("swap-*.json"))]
    for result in [*capacity.values(),*repeats]:
        name=result["model"]
        assert result["revision"]==PINS[name]["revision"]
        before=result.get("swap_before_load",{})
        after=result.get("swap_after_load",{})
        if result.get("parameters") and before and after:
            item=dict(model=name,parameters=result["parameters"],dtype=result["dtype"],trial=result.get("trial","capacity"))
            if after["used_mib"]<=before["used_mib"] and after["swapouts"]==before["swapouts"]:
                no_swapouts.append(item)
                if after["swapins"]==before["swapins"]:
                    no_swap.append(item)
    summary=dict(gate_passed=passed,cache_complete=cache_complete,verified_cache_assets=len(caches),
                 verified_download_bytes=sum(f["bytes"] for c in caches.values() for f in c["files"]),
                 setup_checks={k:v["passed"] for k,v in smoke.items()},selected_dtype=selected,
                 largest_archived_digit_logit_difference=maximum("digit_logits",False),
                 largest_selected_digit_logit_difference=maximum("digit_logits",True),
                 largest_selected_top_two_margin_difference=maximum("margin",True),
                 capacity=capacity,load_only_repeats=repeats,largest_load_without_swap_traffic=max(no_swap,key=lambda x:x["parameters"],default=None),
                 largest_load_without_new_swapouts=max(no_swapouts,key=lambda x:x["parameters"],default=None),
                 hardware=json.loads((raw/"hardware.json").read_text()) if (raw/"hardware.json").exists() else None)
    return parity,summary

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--zip",type=Path)
    parser.add_argument("--out",type=Path,default=ROOT)
    args=parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        raw=ROOT/"raw"
        if args.zip:
            with ZipFile(args.zip) as z:
                for name in z.namelist():
                    path=Path(name)
                    if len(path.parts)==2 and path.parts[0]=="raw": z.extract(name,directory)
            raw=Path(directory)/"raw"
        parity,summary=build(raw)
        args.out.mkdir(parents=True,exist_ok=True)
        for name,data in [("parity",parity),("summary",summary)]:
            (args.out/(name+".json")).write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
        print("Gate passed:",summary["gate_passed"],"Selected dtypes:",summary["selected_dtype"])

if __name__=="__main__":
    main()
