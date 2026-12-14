"""Rebuild M7 retention curves from the archived predictions, without loading weights."""
import argparse
import base64
from collections import defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

LEVELS = (.001, .003, .01, .03, .1, .3)
SEEDS = (7101, 7102, 7103, 7104, 7105)
TYPES = ("q", "k", "v", "o", "up", "gate", "down")
GROUPS = ("shared", "one", "six", "first")
HERE = Path(__file__).resolve().parent


def require(ok, label):
    if not ok:
        raise ValueError(label)


def unpack(data, shape):
    a = np.frombuffer(base64.b64decode(data, validate=True), dtype=np.uint8)
    size = int(np.prod(shape))
    if len(shape) == 1:
        require(a.size == size and a.max() <= 9, "digit vector")
        return a
    require(a.size == (size+7)//8, "board vector")
    return np.unpackbits(a)[:size].reshape(shape)


def hits(pred, gold):
    correct = pred == gold
    if pred.ndim == 1:
        return {"digit": correct}
    return {"exact": correct.reshape(len(pred), -1).all(1), "cell": correct}


def metrics(pred, gold):
    return {ep: (int(h.sum()), h.size) for ep,h in hits(pred,gold).items()}

def metadata(z):
    manifest = json.loads(z.read("manifest.json"))
    members = z.namelist()
    require(len(set(members)) == len(members) and set(members) == set(manifest) | {"manifest.json"}, "ZIP inventory")
    for path, digest in manifest.items():
        require(hashlib.sha256(z.read(path)).hexdigest() == digest, path)
    obj = lambda f: json.loads(z.read("raw/" + f + ".json"))
    inputs = obj("inputs")
    require(hashlib.sha256(z.read("raw/corpus.jsonl")).hexdigest() == inputs["corpus_sha256"], "corpus digest")
    for source, digest in inputs["sources"].items():
        require(manifest["raw/source/"+source] == digest, source)
    for phase in ("gate","sweep"):
        for name, digest in obj(phase+"-env")["runner_sha256"].items():
            require(manifest["runner/"+name] == digest, name)
    require(obj("life-audit")["verified_weight_bytes"] and obj("maze-audit")["comparison_complete"], "archive audits")
    require(manifest["raw/life-audit.json"] ==
            "60c1a1311bfc9dc2d21588b4e615578936818b182c2f4702adbeb5d1febfbf65", "Life published audit")
    if "raw/maze-full-audit.json" in manifest:
        require(manifest["raw/maze-full-audit.json"] ==
                "861b290a30b7ecf6dc446f7fc9fb25b5eb74ca2d8b443a7efd25b728fa688a43", "maze full training replay")
    return obj, inputs


def fits():
    yield "llama4", "digits", True
    yield "regular", "digits", False
    for domain, seeds in [("maze", range(1729, 1737)), ("life", (17,29,43,71))]:
        for seed in seeds:
            for arch in ["tied", "regular"]:
                yield f"{domain}-{seed}-{arch}", domain, arch == "tied"


def mean(values):
    return float(np.mean(values))


def band(curves):
    points = {}
    for group in GROUPS:
        points[group] = sorted((r["exposure"], r["retention"]) for r in curves if r["group"] == group)
        require(len(points[group]) == 6, "incomplete curve")
    if any(y is None for group in ("one","six","shared") for _, y in points[group]):
        return dict(verdict="undefined clean denominator", points=[], interpolated=[])
    controls = [points[g] for g in ("one", "six")]
    results = []
    for x, y in points["shared"]:
        if not all(c[0][0] <= x <= c[-1][0] for c in controls):
            continue
        lower, upper = sorted(float(np.interp(np.log(x), np.log([p[0] for p in c]), [p[1] for p in c])) for c in controls)
        side = "below" if y < lower-1e-12 else "above" if y > upper+1e-12 else "inside"
        distance = y-lower if side == "below" else y-upper if side == "above" else 0.
        results.append(dict(exposure=x, shared=y, lower=lower, upper=upper,
                            position=side, distance_pp=100*distance))
    require(len(results) > 0, "no common support")
    # Between the combined knots the three curves are linear in log exposure.
    # An intersection of the regular curves is an additional knot of their envelope.
    series = {g: (np.log([x for x,_ in points[g]]), [y for _,y in points[g]])
              for g in ("one","six","shared")}
    start = max(xs[0] for xs,_ in series.values())
    end = min(xs[-1] for xs,_ in series.values())
    knots = sorted({start,end} | {x for xs,_ in series.values() for x in xs if start < x < end})
    def value(g, x):
        return float(np.interp(x, *series[g]))
    cross = []
    for left,right in zip(knots,knots[1:]):
        a = value("one",left) - value("six",left)
        b = value("one",right) - value("six",right)
        if a*b < 0:
            cross.append(left + (right-left)*a/(a-b))
    interpolated = []
    for x in sorted(knots+cross):
        lo,hi = sorted([value("one",x), value("six",x)])
        y = value("shared",x)
        interpolated.append(dict(exposure=float(np.exp(x)), shared=y, lower=lo, upper=hi,
                                 distance_pp=100*(y-min(hi,max(lo,y)))))
    return dict(verdict="inside at all tested points" if all(r["position"]=="inside" for r in results)
                else "outside at one or more tested points", points=results, interpolated=interpolated)


def summarize(z):
    obj, inputs = metadata(z)
    pooled = defaultdict(lambda: np.zeros(7, np.float64))
    gates, clean_totals = {}, {}
    driver_peak = rss_peak = count = wall = 0
    expected_files = set()
    for fit, task, tied in fits():
        gate = obj("gate-"+fit)
        shape = gate["shape"]
        visits = (8 if task == "life" else 4) if tied else 1
        expected_shape = {"digits":[320], "maze":[128,9,9], "life":[64,16,16]}[task]
        require(shape == expected_shape and gate["visits"] == visits and gate["passed"], fit)
        gold, clean, ref = [unpack(gate[k], shape) for k in ("gold","clean","reference")]
        if task == "digits":
            w4 = obj(fit+"-w4")
            require(np.array_equal([r["gold"] for r in w4],gold)
                    and np.array_equal(np.argmax([r["digit_logits"] for r in w4], axis=1),ref)
                    and np.array_equal(np.argmax(gate["digit_logits"],axis=1),clean)
                    and max(r["gap"] for r in gate["native"]) <= .05 and len(gate["native"]) == 16, fit)
        else:
            require(gate["native"] and np.mean(clean == ref) >= .98, fit)
        require(np.mean(clean == ref) == gate["archive_agreement"], fit)
        clean_hits = hits(clean,gold)
        clean_counts = metrics(clean,gold)
        gates[fit] = dict(archive_agreement=gate["archive_agreement"], clean=clean_counts,
                          reference=metrics(ref,gold), elapsed_s=gate["elapsed_s"])
        for endpoint, pair in clean_counts.items():
            key = (task, tied, endpoint)
            clean_totals[key] = clean_totals.get(key, np.zeros(2, int)) + pair
        matrices = TYPES if task == "digits" else tuple(t for t in TYPES if t != "gate")
        for matrix in matrices:
            for group in ("shared","first") if tied else ("one","six"):
                uses = {"shared":visits,"first":1,"one":1,"six":6}[group]
                check = gate["groups"][group]
                require(check["restored"] and check["uses"] == uses and check["calls"] == max(visits,uses), "pilot "+fit)
                path = f"raw/rows-{fit}-{matrix}-{group}.jsonl.gz"
                expected_files.add(path)
                present = set()
                for line in gzip.decompress(z.read(path)).splitlines():
                    r = json.loads(line)
                    seed, frac = r["seed"], r["fraction"]
                    require((seed,frac) not in present, "duplicate "+path)
                    present.add((seed,frac))
                    require(r["group"] == group and r["fit"] == fit and r["matrix"] == matrix and r["uses"] == uses, path)
                    norms = r["norms"]
                    require(len(norms) == (6 if group=="six" else 1) and all(np.isfinite(norms)) and min(norms)>0, path)
                    if seed:
                        # FP16 storage rounds small FP32 changes. Use actual values in the secondary export.
                        require(all(abs(v-frac) <= max(.00025, .002*frac) for v in norms), "realized norm "+path)
                    pred = unpack(r["pred"],shape)
                    for ep, success in hits(pred,gold).items():
                        pooled[task,ep,group,matrix,seed,frac] += [
                            success.sum(),success.size,clean_counts[ep][0],mean(norms),
                            uses*mean(norms),1,(success & clean_hits[ep]).sum()]
                    count += 1
                    wall += r["elapsed_s"]
                    driver_peak = max(driver_peak,r["driver_bytes"])
                    rss_peak = max(rss_peak,r["peak_rss"])
                require(present == {(s,l) for s in SEEDS for l in LEVELS}|{(0,None)}, "design "+path)
    require(expected_files == {f for f in z.namelist() if f.startswith("raw/rows-")}, "fit grid")
    points = defaultdict(list)
    curves = []
    for (task,ep,group,mat,seed,frac),(hit,n,base,norm,exposure,models,kept) in pooled.items():
        for label in (mat,"average"):
            for s in ([seed,"mean"] if seed else ["rtn"]):
                points[task,ep,group,label,s,frac].append((hit/n,hit/base if base else None,norm/models,exposure/models,
                                                           kept/base if base else None))
    for (task,ep,group,mat,s,frac),values in points.items():
        uses = {"shared":8 if task=="life" else 4, "first":1,"one":1,"six":6}[group]
        actual = mean([p[2] for p in values])
        curves.append(dict(task=task,endpoint=ep,group=group,matrix=mat,seed=s,
                           fraction=frac,uses=uses,exposure=frac*uses if frac else mean([p[3] for p in values]),
                           realized_fraction=actual,realized_exposure=mean([p[3] for p in values]),
                           accuracy=mean([p[0] for p in values]),
                           baseline_correct_survival=None if values[0][4] is None else mean([p[4] for p in values]),
                           retention=None if values[0][1] is None else mean([p[1] for p in values])))
    bands, matrix_bands = {}, {}
    for task,ep in (("digits","digit"),("maze","exact"),("maze","cell"),("life","exact"),("life","cell")):
        panel_key = task+"-"+ep
        matrix_bands[panel_key] = {m: band([r for r in curves if r["task"]==task and r["endpoint"]==ep
                                            and r["matrix"]==m and r["seed"]=="mean"])
                                  for m in TYPES if task=="digits" or m!="gate"}
        bands[panel_key] = {}
        for s in (*SEEDS,"mean"):
            bands[task+"-"+ep][str(s)] = band([r for r in curves if r["task"]==task and r["endpoint"]==ep
                                                and r["seed"]==s and r["matrix"]=="average"])
    totals = {f"{t}-{'tied' if tied else 'regular'}-{ep}":v.tolist() for (t,tied,ep),v in clean_totals.items()}
    zero = None
    if "raw/zero-noise.json" in z.namelist():
        sham = obj("zero-noise")
        require(sham["source_sha256"] == hashlib.sha256(z.read("runner/sham.py")).hexdigest(), "sham source")
        zero = {}
        for fit in ("llama4","regular"):
            checks = sham["models"][fit]["checks"]
            groups = ("shared","first") if fit=="llama4" else ("one","six")
            require(len(checks)==14 and {(r["matrix"],r["group"]) for r in checks} ==
                    {(m,g) for m in TYPES for g in groups}, "zero-noise coverage")
            zero[fit] = {"changed_digits":sum(r["changed_digits"] for r in checks),
                         "max_abs_logit":max(r["max_abs_logit"] for r in checks)}
    return dict(inputs=inputs,zero_noise=zero,environment=obj("sweep-env"),conditions=count,clean_counts=totals,gates=gates,
                phase_timing=json.loads(z.read("timing.json")),condition_seconds=wall,peak_rss_bytes=rss_peak,peak_sampled_driver_bytes=driver_peak,
                bands=bands,matrix_bands=matrix_bands,curves=curves)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("zip",type=Path)
    p.add_argument("--out",type=Path,default=HERE/"summary.json")
    p.add_argument("--csv",type=Path)
    args = p.parse_args()
    with ZipFile(args.zip) as z:
        result = summarize(z)
    args.out.write_text(json.dumps(result,indent=1,allow_nan=False)+"\n")
    if args.csv:
        with args.csv.open("w", newline="") as f:
            writer = csv.DictWriter(f,fieldnames=result["curves"][0].keys(),lineterminator="\n")
            writer.writeheader()
            writer.writerows(result["curves"])
    print(result["conditions"],"conditions verified.",result["bands"]["digits-digit"]["mean"]["verdict"])


if __name__ == "__main__":
    main()
