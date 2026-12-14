"""Recompute the M6 report from row-level evidence, using only the standard library."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import re
import statistics
import zipfile


MODELS = ("llama4", "regular", "llama32")
SEEDS = (61011, 61012, 61013)
DEPTHS = (1, 2, 4, 8, 16, 32)
HOPS = tuple(range(1,9))


class Evidence:
    def __init__(self, path):
        self.path = path
        self.zip = zipfile.ZipFile(path) if path.is_file() else None

    def read(self, name):
        return self.zip.read(name) if self.zip else (self.path / name).read_bytes()

    def doc(self, name):
        return json.loads(self.read(name))

    def rows(self, tag):
        return [json.loads(x) for x in self.read("raw/"+tag+".jsonl").splitlines()]

    def digest(self, name):
        return hashlib.sha256(self.read(name)).hexdigest()


def verify_prompts(ev):
    manifest = ev.doc("raw/data.json")
    train, test = ev.rows("train"), ev.rows("test")
    chars = {}
    tokens = {}
    graphs = set()
    for split, rows in (("pilot",ev.rows("pilot")), ("train",train), ("test",test)):
        assert ev.digest("raw/"+split+".jsonl") == manifest["prompt_sha256"][split]
        assert len({r["id"] for r in rows}) == len(rows)
        assert Counter(r["hops"] for r in rows) == dict(enumerate(
            {"pilot":[2]*4,"train":[256]*4,"test":[64,64,64,64,64,128,64,64]}[split],1))
        chars[split] = set()
        for r in rows:
            table, start, count, plural = re.fullmatch(
                r"Table: (.+)\. Start at ([A-Za-z]), take ([1-8]) step(s?)\. Answer:",r["text"]).groups()
            pairs = [re.fullmatch(r"([A-Za-z]) -> ([A-Za-z])",e).groups() for e in table.split(", ")]
            graph = dict(pairs)
            assert set(graph) == set(graph.values()) and len(graph) == 12
            key = tuple(sorted(pairs))
            assert key not in graphs
            graphs.add(key)
            chars[split].update(graph)
            cycle = [start]
            for _ in range(11):
                cycle.append(graph[cycle[-1]])
            assert len(set(cycle)) == 12 and graph[cycle[-1]] == start
            assert int(count) == r["hops"] and bool(plural) == (int(count)>1)
            assert cycle[int(count)] == r["answer"]
            assert len(r["ids"]) == 62 and r["ids"][0] == 128000
            assert r["state_seed"] == int.from_bytes(hashlib.sha256(("M6:"+r["id"]).encode()).digest()[:4],"big")
            assert tokens.setdefault(r["answer"],r["gold"]) == r["gold"]
    assert chars["train"].isdisjoint(chars["test"]) and len(tokens) == len(set(tokens.values())) == 52
    return manifest,train,test,{tokens[c] for c in chars["train"]},{tokens[c] for c in chars["test"]}


def ordered_ids(train, seed):
    rng = random.Random(seed)
    groups = [[r["id"] for r in train if r["hops"]==h] for h in range(1,5)]
    for g in groups:
        rng.shuffle(g)
    for start in range(0,256,2):
        batch = sum([g[start:start+2] for g in groups],[])
        rng.shuffle(batch)
        yield batch


def stats(ev, tag, panel, training_tokens, test_tokens):
    rows = ev.rows(tag+"-predictions")
    assert [r["id"] for r in rows] == [r["id"] for r in panel]
    counts = [[0]*6 for h in HOPS]
    six = Counter()
    output_sets = {h:[[0,0] for _ in DEPTHS] for h in HOPS}
    for r, p in zip(rows,panel,strict=True):
        assert r["gold"] == p["gold"] and len(r["top"]) == 6
        assert all(type(t) is int and 0<=t<128256 for t in r["top"])
        hits = [t == p["gold"] for t in r["top"]]
        h = p["hops"]
        for j,hit in enumerate(hits):
            counts[h-1][j] += int(hit)
            output_sets[h][j][0] += int(r["top"][j] in training_tokens)
            output_sets[h][j][1] += int(r["top"][j] in test_tokens)
        if h == 6:
            six["gains"] += int(hits[3] and not hits[2])
            six["losses"] += int(hits[2] and not hits[3])
    denominators = Counter(r["hops"] for r in panel)
    acc = [[num/denominators[h] for num in counts[h-1]] for h in HOPS]
    pp = 100*(six["gains"]-six["losses"])/denominators[6]
    assert math.isclose(pp,100*(acc[5][3]-acc[5][2]),abs_tol=1e-9)
    return dict(correct=counts, accuracy=acc, six_hop=dict(**six,delta_pp=pp),
                predicted_train_test_alphabet_counts=output_sets)


def audit(ev):
    if ev.zip:
        manifest = ev.doc("manifest.json")
        assert set(ev.zip.namelist()) == set(manifest) | {"manifest.json"}
        assert all(ev.digest(name)==digest for name,digest in manifest.items())
    data,train,panel,train_tokens,test_tokens = verify_prompts(ev)
    specs = ev.doc("models.json")
    host = ev.doc("raw/host.json")
    out = dict(host=host,data=data,checkpoints=specs,depths=DEPTHS,hops=HOPS,seeds=SEEDS,
               test_counts=[sum(r["hops"]==h for r in panel) for h in HOPS],models={})
    wall = []
    step_times = []
    peak = []
    for name in MODELS:
        model = dict(trained={})
        out["models"][name] = model
        receipt = ev.doc(f"raw/gate-{name}.json")
        gate = receipt["gate"]
        assert gate["passed"] and gate["zero_adapter_exact"] and gate["frozen"]
        assert all(c["finite"] and c["error"]<.001 and c["top"]==c["native_top"] for c in gate["native"].values())
        assert len(gate["visit_grad_norms"]) == (1 if name=="regular" else 4)
        assert all(0<x<float("inf") for x in [*gate["visit_grad_norms"],gate["adapter_grad_norm"],gate["max_logit_change"]])
        model["gate"] = gate
        for stage,seed in [("gate",None),("zero",None),*(("trained",s) for s in SEEDS)]:
            tag = f"{stage}-{name}" + (f"-{seed}" if seed else "")
            receipt = ev.doc(f"raw/{tag}.json")
            assert receipt["weights"] == specs[name] and receipt["seed"]==seed and receipt["stage"]==stage
            assert receipt["tag"] == tag and receipt["dtype"] == "float32"
            assert ev.read(f"raw/{tag}.log")
            for path,digest in receipt["sources"].items():
                if path=="worker.py" and ev.digest(path) != digest:
                    path="raw/worker-before-adapter-export.py"
                assert ev.digest(path)==digest
            wall.append(receipt["worker"]["wall_seconds"])
            peak.append(receipt["worker"]["sampled_metal_bytes"])
            if "packages" in out:
                assert out["packages"] == receipt["packages"]
            out["packages"],out["platform"],out["python"] = receipt["packages"],receipt["machine"],receipt["python"]
            if stage=="gate":
                continue
            grid = stats(ev,tag,panel,train_tokens,test_tokens)
            grid["evaluation"] = receipt["evaluation"]
            if stage=="zero":
                model["zero"]=grid
                continue
            steps = ev.rows(tag+"-steps")
            assert len(steps)==128
            for i,(row,ids) in enumerate(zip(steps,ordered_ids(train,seed),strict=True),1):
                assert row["ids"]==ids and row["step"]==i
                assert all(math.isfinite(row[k]) and row[k]>0 for k in ("loss","grad_norm","seconds"))
            times = [row["seconds"] for row in steps]
            step_times.extend(times)
            training=receipt["training"]
            assert training["trainable"] == gate["trainable"]
            if not ev.zip:
                assert ev.digest("adapters/"+training["adapter_file"])==training["adapter_sha256"]
            grid["training"] = dict(**training, mean_step_s=statistics.mean(times),median_step_s=statistics.median(times),
                                    first_16_loss=statistics.mean(s["loss"] for s in steps[:16]),
                                    last_16_loss=statistics.mean(s["loss"] for s in steps[-16:]))
            model["trained"][str(seed)] = grid
        runs = list(model["trained"].values())
        mean = [[statistics.mean(run["accuracy"][i][j] for run in runs) for j in range(6)] for i in range(8)]
        delta = [run["six_hop"]["delta_pp"] for run in runs]
        j = 0 if name=="regular" else 2
        pre = statistics.mean(model["zero"]["accuracy"][i][j] for i in range(4))
        post = statistics.mean(mean[i][j] for i in range(4))
        model.update(mean_accuracy=mean, six_hop_delta_pp=delta, mean_six_hop_delta_pp=statistics.mean(delta),
                     short_hops=dict(training_depth=DEPTHS[j],zero=pre,trained=post,delta_pp=100*(post-pre)),
                     six_hop_best_depths=[d for d,a in zip(DEPTHS,mean[5]) if a==max(mean[5])])
    replay = ev.doc("raw/adapter-replay.json")
    assert replay["depths"] == list(DEPTHS)
    assert replay["ids"] == [r["id"] for r in panel if r["hops"] == 6][:8]
    assert set(replay["adapters"]) == {f"trained-{n}-{s}" for n in MODELS for s in SEEDS}
    for name in MODELS:
        for seed in SEEDS:
            tag = f"trained-{name}-{seed}"
            saved = replay["adapters"][tag]
            training = out["models"][name]["trained"][str(seed)]["training"]
            assert saved["adapter_sha256"] == training["adapter_sha256"]
            original = {r["id"]:r["top"] for r in ev.rows(tag+"-predictions")}
            assert saved["top"] == [original[i] for i in replay["ids"]]
    out["verified_adapter_predictions"] = len(replay["adapters"])*len(replay["ids"])*len(DEPTHS)
    primary = out["models"]["llama4"]
    deltas = primary["six_hop_delta_pp"]
    verdict = ("supports" if min(deltas)>0 and statistics.mean(deltas)>=5 else
               "counts_against" if max(deltas)<=0 else "inconclusive")
    diff = [x-y for x,y in zip(deltas,out["models"]["regular"]["six_hop_delta_pp"])]
    out.update(primary_verdict=verdict, six_hop_majority_at_8=primary["mean_accuracy"][5][3]>=.5,
               paired_difference_pp=diff, mean_paired_difference_pp=statistics.mean(diff),
               worker_wall_seconds=sum(wall), total_step_seconds=sum(step_times),
               max_worker_sampled_metal_bytes=max(peak))
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("evidence", type=Path, help="experiment directory or results ZIP")
    p.add_argument("output",type=Path)
    args=p.parse_args()
    result=audit(Evidence(args.evidence))
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+"\n")
    print(result["primary_verdict"], result["models"]["llama4"]["six_hop_delta_pp"])
