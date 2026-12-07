"""Rebuild scores, paired contrasts, costs and seed intervals from the raw Kaggle continuations."""
import argparse
import csv
import hashlib
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

from tasks import make_cases, make_prompt, score

SEEDS = (1729, 1730, 1731, 1732)
ITEMS = 2
TRAINED = dict(ouro14=4, ouro26=4, r4=4, r8=8, r16=16, r32=32, regular=1)
GRID = {"ouro14": [1,2,3,4,8], "ouro26": [1,2,3,4,8], "r4": [1,2,4,8],
        "r8": [4,8,16], "r16": [8,16,32], "r32": [16,32,64], "regular": [1]}
KEY_FIELDS = ("seed", "item", "dependencies", "error", "wording", "shots")
PINS = {
    "ouro14": "574fa66cb8bf5abdc979642d01cf2b79b16bfab1",
    "ouro26": "1ed04250da1a9936042725d302e81c8fa2ab5abd",
    "regular": "004e96ace360c1a37c08f4555227136e845087b3",
    "r4": "c466903f9ab35d827438d6a3fffcca95c47a5c1e",
    "r8": "45f95e3b88202225e9f948db4441a188b38e7d15",
    "r16": "157b949fdb897c0476551b8d27978310cd991268",
    "r32": "a5f6f126e9d9302445346844f1d7d29d111a06eb",
}
SCORES = ("valid_json", "tool_name", "arguments", "exact")
COSTS = ("selected_depth", "blocks_per_token", "block_tokens", "padded_block_tokens", "generated_tokens")
FIGURE_CASE = (1729, 0, 2, True, "direct", 2)


def blocks(model, depth):
    if model == "regular":
        return 16
    if model.startswith("ouro"):
        return depth * {"ouro14": 24, "ouro26": 48}[model]
    return 8 + 6 * depth


def key_of(row):
    return tuple(row[k] for k in KEY_FIELDS)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def expected_cases(pilot=False):
    seeds,items = ((2801,),1) if pilot else (SEEDS,ITEMS)
    wordings = ("direct",) if pilot else ("direct","manual")
    cases = {}
    for seed in seeds:
        for case in make_cases(seed,items):
            for wording in wordings:
                for shots in (0, 2):
                    r = dict(case, wording=wording, shots=shots, prompt=make_prompt(case,wording,shots))
                    k = key_of(r)
                    require(k not in cases, f"Duplicate case from generator: {k}")
                    cases[k] = r
    require(len(cases) == len(seeds)*items*3*2*len(wordings)*2, "Incomplete factorial design")
    for (s,i,d,_,w,h), case in cases.items():
        require(case["target"] == cases[s,i,d,False,w,h]["target"], "Error changed gold call")
    return cases


def check_run(directory):
    report = json.loads((directory/"run.json").read_text())
    require(len(report["cards"])==2 and all("T4" in c for c in report["cards"]),
            "Expected a pair of T4 GPUs")
    require(report["exit_codes"]==dict.fromkeys(TRAINED,0), "Missing or failed model workers")
    for name in ("audit.py","tasks.py","models.py","worker.py","PREREGISTRATION.md"):
        source = (directory/"source"/name).read_bytes()
        require(hashlib.sha256(source).hexdigest()==report["sources"][name],
                f"Archived source hash mismatch: {name}")
        require(source==(Path(__file__).resolve().parent/name).read_bytes(),
                f"Local source and archive disagree: {name}")


def check_precision(directory):
    """Compare full vocabulary vectors independently of the Kaggle validation implementation."""
    import numpy as np
    precision = []
    for m,t in TRAINED.items():
        checks = json.loads((directory/f"{m}-reference.json").read_text())
        require(checks["name"]==m and checks["revision"]==PINS[m] and "T4" in checks["gpu"],
                f"{m}: wrong checkpoint or accelerator")
        require(checks["passed"] and checks["trained_depth"]==t, f"{m}: failed reference gate")
        with np.load(directory/f"{m}-logits.npz", allow_pickle=False) as arrays:
            valid_keys = set()
            for i in (0,1):
                depths = [t] if i or m=="regular" else [1,t,t+1]
                for d in depths:
                    prefix = f"p{i}_d{d}"
                    require(checks["executed_blocks"][prefix]==[blocks(m,d)]*2, prefix+" block hooks")
                    for phase in ("prefill","decode"):
                        key = prefix+"_"+phase
                        a = arrays[key+"_actual"].astype(np.float64)
                        modes = ("native16","native32") if d==t else ("native16",)
                        for mode in modes:
                            r = arrays[key+"_"+mode].astype(np.float64)
                            require(a.ndim==1 and a.shape==r.shape and a.size>10000 and
                                    np.isfinite(a).all() and np.isfinite(r).all(), key+" invalid logits")
                            ac = a - a.mean()
                            rc = r - r.mean()
                            relative_rms = np.linalg.norm(ac-rc)/np.linalg.norm(rc)
                            logp = r - np.logaddexp.reduce(r)
                            logq = a - np.logaddexp.reduce(a)
                            kl = np.dot(np.exp(logp), logp-logq)
                            rms_limit, kl_limit = (.08,.03) if mode=="native32" else (.025,.005)
                            saved = checks["checks"][key+"_"+mode]
                            values = dict(relative_rms=float(relative_rms),kl=float(kl),
                                          max_abs=float(np.abs(a-r).max()), actual_top1=int(a.argmax()),
                                          reference_top1=int(r.argmax()))
                            require(saved["passed"] and kl<=kl_limit and relative_rms<=rms_limit
                                    and all(math.isclose(saved[k],v,rel_tol=1e-7,abs_tol=1e-9)
                                            for k,v in values.items()), f"{m} {key} {mode}: reference")
                            precision.append(dict(model=m,probe=i,depth=d,phase=phase,reference=mode,**values))
                            valid_keys.update((key+"_actual",key+"_"+mode))
            require(valid_keys==set(arrays.files), m+" unexpected reference arrays")
    return precision


def check_stop(row,label):
    text,raw,stop = row["text"],row["raw_decoded"],row["stop"]
    count = len(row["token_ids"])
    require(1<=count<=48 and (stop!="limit" or count==48),label+" generation cap")
    if stop=="newline":
        line = re.search(r"[^\r\n]*\S[^\r\n]*?(?:\r\n|\n|\r)",raw,flags=re.ASCII)
        require(line is not None and raw[:line.end()].rstrip("\r\n")==text,label+" line protocol")
    elif stop=="limit":
        require(raw==text,label+" cutoff")
    else:
        require(stop=="eos" and raw.startswith(text),label+" EOS")


def read_calls(path, pilot=False):
    cases = expected_cases(pilot)
    grid = {m:[t] for m,t in TRAINED.items()} if pilot else GRID
    indexed, lengths = {}, {}
    with open(path, encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            r = json.loads(line)
            m, d, k = r["model"], r["depth"], key_of(r)
            label = f"{path}:{line_number} ({m}, {d}, {k})"
            require(m in grid and d in grid[m] and k in cases, label+" unexpected key")
            require(r["revision"]==PINS[m],label+" checkpoint revision")
            require((m,d,k) not in indexed, label+" duplicate")
            for field, expected in cases[k].items():
                require(r[field] == expected, label+" mismatched "+field)
            family = m if m.startswith("ouro") else "llama"
            n, width, ids = r["prompt_tokens"], r["prefill_width"], r["token_ids"]
            require(type(n) is int and type(width) is int and 0 < n <= width, label+" prefill")
            require(n == lengths.setdefault((family,k), n), label+" changed input length")
            require(isinstance(r["text"],str) and isinstance(ids,list) and ids
                    and all(type(t) is int and t>=0 for t in ids), label+" continuation")
            check_stop(r,label)
            count = blocks(m,d)
            processed = n+len(ids)-1
            for field,val in {"processed_tokens":processed,"blocks_per_token":count,
                              "block_tokens":processed*count,
                              "padded_block_tokens":(width+len(ids)-1)*count}.items():
                require(r[field]==val, label+" mismatched "+field)
            if m.startswith("ouro") and d==TRAINED[m]:
                cdf = r["gate_cdf"]
                require(len(cdf)==d and cdf[-1]==1 and sorted(cdf)==cdf and
                        all(math.isfinite(v) and 0<=v<=1 for v in cdf), label+" gate CDF")
                gate = next(i for i,v in enumerate(cdf,1) if v>=0.5)
                require(gate==r["gate_depth"], label+" gate depth")
            scores = score(r["text"],cases[k]["target"])
            indexed[m,d,k] = {**r, **{f:int(scores[f]) for f in SCORES}, "generated_tokens":len(ids)}
    missing = [(m,d,k) for m in grid for d in grid[m] for k in cases if (m,d,k) not in indexed]
    require(not missing, f"{len(missing)} missing predictions; first: {missing[:1]}")
    return cases,indexed


def interval(grouped):
    """Two-sided t interval for four independent, equally weighted data-seed panels."""
    means = [statistics.mean(statistics.mean(values) for values in grouped[s].values()) for s in SEEDS]
    radius = 3.182446305284263*statistics.stdev(means)/math.sqrt(len(SEEDS))
    center = statistics.mean(means)
    result = {str(s):v for s,v in zip(SEEDS,means)}
    for s,v in zip(SEEDS,means):
        item_means = [statistics.mean(values) for values in grouped[s].values()]
        require(len(item_means)==2, "Incomplete pair of items in seed panel")
        halfwidth = 12.706204736432095*statistics.stdev(item_means)/math.sqrt(2)
        result[f"{s}_low95"] = v-halfwidth
        result[f"{s}_high95"] = v+halfwidth
    return {**result, "mean":center, "low95":center-radius, "high95":center+radius}


def selected_depth(setting, model, case):
    if isinstance(setting,int):
        return setting
    t = TRAINED[model]
    deep = case["error"] if setting=="error-deep" else not case["error"]
    return t if deep else t//2


def strata(cases):
    groups = {"all":list(cases)}
    for f,values in [("dependencies",(0,1,2)), ("error",(False,True)),
                     ("wording",("direct","manual")), ("shots",(0,2))]:
        for v in values:
            groups[f"{f}={v}"] = [k for k,c in cases.items() if c[f]==v]
    for f,g in [("dependencies","error"),("wording","shots")]:
        for a,b in sorted({(c[f],c[g]) for c in cases.values()}):
            groups[f"{f}={a},{g}={b}"] = [k for k,c in cases.items() if c[f]==a and c[g]==b]
    return groups


def summarise(cases, indexed):
    stats = []
    groups = strata(cases)
    def add(model,setting,contrast,stratum,metric,values):
        grouped = defaultdict(lambda: defaultdict(list))
        for key,value in values:
            grouped[key[0]][key[1]].append(value)
        counts = [sum(map(len,grouped[s].values())) for s in SEEDS]
        require(min(counts)==max(counts) and min(counts)>0, "Unbalanced seed panel")
        stats.append(dict(model=model,setting=setting,contrast=contrast,stratum=stratum,metric=metric,
                          n_per_seed=counts[0], **interval(grouped)))
    def pairs(field,a,b):
        idx = KEY_FIELDS.index(field)
        return [(k,(*k[:idx],b,*k[idx+1:])) for k in cases if k[idx]==a]

    for m,depths in GRID.items():
        native = TRAINED[m]
        modes = list(depths) + ([] if m=="regular" else ["error-deep","success-deep"])
        if m.startswith("ouro"):
            modes.append("gate")
        for mode in modes:
            calls = {}
            for k,c in cases.items():
                probe = indexed[m,native,k]
                depth = probe["gate_depth"] if mode=="gate" else selected_depth(mode,m,c)
                row = dict(indexed[m,depth,k], selected_depth=depth)
                if mode=="gate":
                    # Replay starts from scratch after choosing the call's depth, including at four.
                    row["block_tokens"] += probe["prompt_tokens"]*probe["blocks_per_token"]
                    row["padded_block_tokens"] += probe["prefill_width"]*probe["blocks_per_token"]
                calls[k] = row
            metrics = SCORES + COSTS
            if m.startswith("ouro") and mode==native:
                metrics += ("gate_depth",)
            for group,keys in groups.items():
                for f in metrics:
                    add(m,mode,"value",group,f,((k,calls[k][f]) for k in keys))
            for field,a,b in [("error",True,False),("dependencies",2,0),
                              ("wording","manual","direct"),("shots",2,0)]:
                for f in metrics:
                    add(m,mode,f"{field}:{a}-{b}","all",f,
                        ((k,calls[k][f]-calls[j][f]) for k,j in pairs(field,a,b)))
            references = {}
            if mode!=native:
                references["minus-trained"] = {k:indexed[m,native,k] for k in cases}
            if mode=="error-deep":
                references["minus-reversed"] = {k:indexed[m,selected_depth("success-deep",m,c),k]
                                                  for k,c in cases.items()}
            if m.startswith("r") and m!="regular":
                references["minus-regular"] = {k:indexed["regular",1,k] for k in cases}
            for contrast,ref in references.items():
                for group,keys in groups.items():
                    for f in SCORES + ("block_tokens",):
                        add(m,mode,contrast,group,f,((k,calls[k][f]-ref[k][f]) for k in keys))
                if contrast=="minus-trained":
                    for field,a,b in [("error",True,False),("dependencies",2,0)]:
                        for f in SCORES:
                            add(m,mode,contrast,field+" interaction",f,
                                ((k,calls[k][f]-ref[k][f]-calls[j][f]+ref[j][f])
                                 for k,j in pairs(field,a,b)))
    return stats


def pilot_counts(calls):
    """Recognized call needs an advertised name and object-valued arguments."""
    result = []
    for model in TRAINED:
        for shots in (0,2,"all"):
            rows = [r for (m,d,k),r in calls.items() if m==model and shots in ("all",r["shots"])]
            recognized = 0
            for row in rows:
                if row["valid_json"]:
                    obj = json.loads(row["text"])
                    if isinstance(obj,dict) and obj.get("name") in ("book_air","book_rail"):
                        recognized += int(isinstance(obj.get("arguments"),dict))
            result.append(dict(model=model,shots=shots,n=len(rows),recognized_call=recognized,
                               **{f:sum(r[f] for r in rows) for f in SCORES},
                               stopped_at_limit=sum(r["stop"]=="limit" for r in rows)))
    return result


def policy_checks(stats):
    result = []
    lookup = {(r["model"],r["setting"],r["contrast"],r["stratum"],r["metric"]):r for r in stats}
    for model in TRAINED:
        if model=="regular":
            continue
        modes = ["error-deep","success-deep"] + (["gate"] if model.startswith("ouro") else [])
        for mode in modes:
            prefix = (model,mode,"minus-trained","all")
            acc, cost = (lookup[prefix+(metric,)] for metric in ("exact","block_tokens"))
            result.append(dict(model=model,setting=mode,accuracy_change=acc["mean"],
                               accuracy_low95=acc["low95"],block_token_change=cost["mean"],
                               block_token_high95=cost["high95"],
                               passes=acc["low95"]>=-.05 and cost["high95"]<0))
    return result


def write_stats(path, rows):
    with open(path,"w",newline="",encoding="utf-8") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rows",type=Path)
    p.add_argument("--out",type=Path,default=Path("."))
    args = p.parse_args()
    check_run(args.rows.parent)
    cases,calls = read_calls(args.rows)
    _,pilot = read_calls(args.rows.parent/"pilot.jsonl",pilot=True)
    precision = check_precision(args.rows.parent)
    args.out.mkdir(exist_ok=True,parents=True)
    write_stats(args.out/"reference-checks.csv",precision)
    write_stats(args.out/"pilot-counts.csv",pilot_counts(pilot))
    stats = summarise(cases,calls)
    write_stats(args.out/"policy-checks.csv",policy_checks(stats))
    write_stats(args.out/"estimates.csv",stats)
    print(json.dumps(dict(sha256=hashlib.sha256(args.rows.read_bytes()).hexdigest(),
                          calls=len(calls),cases=len(cases),estimates=len(stats)),indent=2))
