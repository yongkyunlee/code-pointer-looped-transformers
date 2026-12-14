"""Recompute the M3 report and every node's threshold crossing from archived observations."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import statistics

import numpy as np

from task import DISPLAY, SEEDS, bucket, examples, record, schedule


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ranks(values):
    x = np.asarray(values)
    _, indices, counts = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[indices]


def rho(heights, loops):
    if len(set(heights)) < 2 or len(set(loops)) < 2:
        return None
    return float(np.corrcoef(ranks(heights), ranks(loops))[0,1])


def probe_summary(slots):
    loops = [s["first_loop"] for s in slots]
    readable = [s for s in slots if s["first_loop"] is not None]
    freq = Counter(s["first_loop"] for s in readable)
    return dict(nodes=len(slots), read=len(readable), coverage=len(readable)/len(slots),
                exact_height=sum(s["height"] == s["first_loop"] for s in slots)/len(slots),
                rho_censored=rho([s["height"] for s in slots],[v or 13 for v in loops]),
                rho_readable=rho([s["height"] for s in readable],[s["first_loop"] for s in readable]),
                largest_single_loop_share=max(freq.values(),default=0)/len(slots),
                majority_at_threshold=sum(s["majority"] >= 44 for s in slots),
                first_loop_counts=[freq[i] for i in range(1,13)])


def probe_rows(data, predictions, seed):
    rows, cursor = [], 0
    for i, t in enumerate([*data["templates"], data["display"]]):
        examples_ = t["expressions"]
        slot_meta = record(t["template"])[1]
        width = len(slot_meta)
        truth = []
        for expr in examples_:
            nodes = record(expr)[1]
            assert [(p,h) for p,_,h in nodes] == [(p,h) for p,_,h in slot_meta]
            truth.append([v for _,v,_ in nodes])
        truth = np.array(truth)
        n = len(truth)
        assert n == 48
        pred = predictions[cursor:cursor+n*width].reshape(n,width,12)
        counts = (pred == truth[:,:,None]).sum(0)
        display = i == len(data["templates"])
        for j, (pos, value, height) in enumerate(slot_meta):
            correct = counts[j].tolist()
            first = next((k+1 for k,v in enumerate(correct) if 10*v >= 9*n), None)
            rows.append(dict(seed=seed, template="display" if display else i, depth=slot_meta[-1][2],
                             close_index=pos, height=height, majority=int(np.bincount(truth[:,j]).max()),
                             first_loop=first, correct=correct))
            if display:
                rows[-1].update(digit=value, predictions=predictions[-width+j].tolist())
        cursor += n*width
    assert len(predictions) == cursor + len(record(DISPLAY)[1])
    return rows


def audit(raw, out, verify_streams):
    gate = read(raw/"gate.json")
    env = gate["environment"]
    assert gate["passed"] and all(row["ok"] for row in gate["oracle"])
    assert gate["common_initial"] and gate["padding_max_difference"] <= 1e-5
    assert gate["layer_calls"] == {"looped":[0,1]*12,"regular":list(range(8))}
    for name, fit in gate["fits"].items():
        assert fit["correct"] == sum(a==b for a,b in zip(fit["prediction"],fit["target"])) >= 11
    assert gate["exits"] == 12 and gate["probe_check_correct"] == 50
    for filename, sha in env["source_sha256"].items():
        assert digest(Path(__file__).resolve().parent/filename) == sha
    data = read(raw/"expressions.json")
    observed = [t for slot in [*data["templates"],data["display"]] for t in slot["expressions"]]
    collections = [data["test"], data["probe_fit"], observed]
    for group, b in zip(collections,(7,8,9)):
        assert len(set(group)) == len(group) and DISPLAY not in group and all(bucket(t)==b for t in group)
    assert Counter(t["depth"] for t in data["templates"]) == {d:12 for d in range(5,9)}
    assert Counter(record(t)[1][-1][2] for t in data["probe_fit"]) == {d:128 for d in range(1,11)}
    nodes = [record(t)[1] for t in data["test"]]
    y = np.array([n[-1][1] for n in nodes])
    depth = np.array([n[-1][2] for n in nodes])
    assert Counter(depth) == {d:192 for d in range(1,11)}
    eval_meta = read(raw/"evaluation.json")
    data_hash = digest(raw/"expressions.json")
    assert eval_meta["expression_sha256"] == data_hash
    strata = [depth == d for d in range(1,11)]
    prior = [np.bincount(y[m]).max().item()/int(m.sum()) for m in strata]
    all_rows, seeds = [], []
    for seed in SEEDS:
        per_seed = {"seed":seed}
        logs, hashes = [], []
        for kind in ("looped","regular"):
            path = raw/str(seed)/kind
            fit = read(path/"fit.json")
            meta = read(path/"measurement.json")
            assert fit["source_commit"] == env["source_commit"] and meta["expression_sha256"] == data_hash
            assert fit["seed"] == meta["seed"] == seed and fit["kind"] == meta["kind"] == kind
            assert fit["updates"] == 1800 and fit["weight_sha256"] == digest(path/"weights.pt")
            assert digest(path/"steps.csv") == fit["log_sha256"]
            assert digest(path/"predictions.npz") == meta["prediction_sha256"]
            with (path/"steps.csv").open() as f:
                rows = list(csv.DictReader(f))
            assert [int(r["step"]) for r in rows] == list(range(1,1801))
            assert all(math.isfinite(float(r["loss"])) and math.isfinite(float(r["gradient_norm"])) for r in rows)
            assert Counter(int(r["depth"]) for r in rows) == {d:450 for d in range(1,5)}
            expected_exits = schedule(random.Random(seed+20000),range(1,7))
            assert all(int(r["loops_or_groups"]) == (next(expected_exits) if kind=="looped" else 4) for r in rows)
            logs.append([(r["batch_sha256"], int(r["depth"])) for r in rows])
            hashes.append(fit["data_sha256"])
            with np.load(path/"predictions.npz") as raw_pred:
                pred = raw_pred["roots"]
                assert pred.shape == (1920,12 if kind=="looped" else 1) and np.all(pred < 10)
                accuracy = np.array([(pred[m] == y[m,None]).mean(0) for m in strata])
                per_seed[kind] = dict(depth_accuracy=accuracy.tolist(), held_out=accuracy[4:8,-1].mean().item(),
                                      parameters=fit["parameters"], train_seconds=fit["elapsed_seconds"],
                                      eval_seconds=meta["elapsed_seconds"],data_sha256=fit["data_sha256"],
                                      peak_rss_bytes=max(meta["peak_process_rss_bytes"],fit["peak_process_rss_bytes"]))
                root_ops = np.array([t.split()[0][1:] for t in data["test"]])
                diagnostic = {}
                for label, depth_mask in (("depth_1",depth==1),("depths_5_8",(depth>=5)&(depth<=8))):
                    diagnostic[label] = {}
                    for op in ("MIN","MAX","SM"):
                        mask = depth_mask & (root_ops==op)
                        diagnostic[label][op] = dict(expressions=int(mask.sum()),
                                                     correct=int((pred[mask,-1]==y[mask]).sum()))
                per_seed[kind]["exploratory_root_operator"] = diagnostic
                if kind == "looped":
                    assert digest(path/"probes.pt") == meta["probe_sha256"]
                    node_pred = raw_pred["nodes"]
                    assert node_pred.shape[1] == 12 and np.all(node_pred < 10)
                    all_rows.extend(probe_rows(data,node_pred,seed))
        assert hashes[0] == hashes[1] and logs[0] == logs[1]
        if verify_streams:
            rng = random.Random(10000 + seed)
            levels = schedule(rng,range(1,5))
            stream = hashlib.sha256()
            for old, d in logs[0]:
                assert next(levels) == d
                texts = examples(rng,d,32,range(7))
                payload = ("\n".join(texts)+"\n").encode()
                assert hashlib.sha256(payload).hexdigest() == old
                stream.update(payload)
            assert stream.hexdigest() == hashes[0]
        slots = [r for r in all_rows if r["seed"] == seed and r["template"] != "display"]
        per_seed["probe"] = probe_summary(slots)
        per_seed["probe_by_height"] = {h:probe_summary([r for r in slots if r["height"]==h])
                                       for h in sorted({r["height"] for r in slots})}
        per_seed["difference"] = per_seed["looped"]["held_out"] - per_seed["regular"]["held_out"]
        seeds.append(per_seed)
    deltas = [s["difference"] for s in seeds]
    mean = statistics.mean(deltas)
    margin = 3.182446305284263 * statistics.stdev(deltas)/2
    supporting = sum(p["coverage"] >= .8 and p["exact_height"] >= .7 and
                     (p["rho_censored"] or 0) >= .7 for p in (s["probe"] for s in seeds))
    concentrated = sum(s["probe"]["largest_single_loop_share"] >= .8 for s in seeds)
    curves = {k:np.mean([s[k]["depth_accuracy"] for s in seeds],axis=0).tolist() for k in ("looped","regular")}
    summary = dict(gate=dict(passed=True, oracle_expressions=len(gate["oracle"]),
                             training_correct={k:f["correct"] for k,f in gate["fits"].items()}),
                   environment=env, expression_sha256=data_hash, seeds=seeds, depth_accuracy=curves,
                   majority_baseline=prior, primary=dict(mean=mean,paired_t95=[mean-margin,mean+margin]),
                   timing=dict(supporting_seeds=supporting,concentrated_seeds=concentrated),
                   display=[r for r in all_rows if r["template"]=="display" and r["seed"]==1729],
                   train_seconds=sum(s[k]["train_seconds"] for s in seeds for k in curves),
                   eval_seconds=eval_meta["elapsed_seconds"],gate_seconds=gate["elapsed_seconds"],
                   peak_rss_bytes=max([gate["peak_rss_bytes"],eval_meta["peak_process_rss_bytes"]]+
                                      [s[k]["peak_rss_bytes"] for s in seeds for k in curves]))
    out.mkdir(exist_ok=True,parents=True)
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    with (out/"node-readability.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["seed","template","depth","close_index","height","majority_count","first_loop"]+
                   [f"correct_loop_{k}" for k in range(1,13)])
        for r in all_rows:
            w.writerow([r[k] for k in ("seed","template","depth","close_index","height","majority","first_loop")]
                       + r["correct"])
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw",type=Path,default=Path("raw"))
    parser.add_argument("--out",type=Path,default=Path("."))
    parser.add_argument("--verify-streams",action="store_true")
    args = parser.parse_args()
    s = audit(args.raw,args.out,args.verify_streams)
    print("Verified eight fits and reconstructed the root comparison and every node crossing.",s["primary"])

