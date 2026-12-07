"""Sample the frozen P2 item panel from pinned dataset revisions. Runs locally; output is embedded in the notebook.

Usage: python prepare.py DATA_DIR  (DATA_DIR holds thf.csv, cc.json, popqa.tsv downloaded from SOURCES)
"""
import ast
import csv
import gzip
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCES = {
    "twohopfact": dict(url="https://raw.githubusercontent.com/google-deepmind/latent-multi-hop-reasoning/"
                           "b241cf3263756eca87cfc39d679673996e802642/datasets/TwoHopFact.csv",
                       license="Apache-2.0", file="thf.csv"),
    "compceleb": dict(url="https://raw.githubusercontent.com/ofirpress/self-ask/"
                          "559e56ec1ba8dc93cf63c4148ec1f4717caf4b60/datasets/compositional_celebrities.json",
                      license="MIT", file="cc.json"),
    "popqa": dict(url="https://huggingface.co/datasets/akariasai/PopQA/resolve/"
                      "098765c79ea10a2cb19c828324e33281b8336ec0/test.tsv",
                  license="not stated on the dataset card", file="popqa.tsv"),
}
QA_PREFIX = ("Question: What is the capital of Japan?\nAnswer: Tokyo\n\n"
             "Question: Who wrote the play Hamlet?\nAnswer: William Shakespeare\n\n"
             "Question: What is the official language of the country where the Eiffel Tower is?\nAnswer: French\n\n")
# Rerun thf3: TwoHopFact cloze prompts with three fixed complete-sentence demonstrations.
CLOZE_PREFIX = ("The capital of Japan is Tokyo.\n"
                "The author of the play Hamlet is William Shakespeare.\n"
                "The official language of the country where the Eiffel Tower is located is French.\n")
PER_THF_CATEGORY = 40
THF_CAP = 1500
PER_CC_CATEGORY = 50
POPQA_PER_TERCILE = 500


def aliases(*groups):
    out = []
    for g in groups:
        for a in g:
            a = str(a).strip()
            if a and a not in out:
                out.append(a)
    return out


def tuple_aliases(text):
    v = ast.literal_eval(text) if text else ()
    flat = []
    for x in v:
        flat.extend(x if isinstance(x, (tuple, list)) else [x])
    return [str(x) for x in flat]


def twohopfact(path, rng):
    by_cat = defaultdict(list)
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            p1, p2, p12 = row["r1(e1).prompt"], row["r2(e2).prompt"], row["r2(r1(e1)).prompt"]
            if not (p1 and p2 and p12):
                continue
            a2 = aliases([row["e2.value"]], tuple_aliases(row["e2.aliases"]))
            a3 = aliases([row["e3.value"]], tuple_aliases(row["e3.aliases"]))
            if not a2 or not a3 or row["e2.value"].lower() in p12.lower():
                continue
            by_cat[row["category"]].append(dict(uid=row["uid"], category=row["category"], p1=p1, p2=p2, p12=p12,
                                                bridge=row["e2.value"], a2=a2, a3=a3))
    items = []
    for cat in sorted(by_cat):
        rows = by_cat[cat]
        take = rng.permutation(len(rows))[:PER_THF_CATEGORY]
        items.extend(rows[i] for i in sorted(take))
    if len(items) > THF_CAP:
        items = [items[i] for i in sorted(rng.permutation(len(items))[:THF_CAP])]
    out = []
    for it in items:
        g = f"thf-{it['uid']}"
        meta = dict(group=g, source="twohopfact", category=it["category"], bridge=it["bridge"])
        out.append(dict(id=g + "-hop1", kind="hop1", prompt=it["p1"], answers=it["a2"], **meta))
        out.append(dict(id=g + "-hop2", kind="hop2", prompt=it["p2"], answers=it["a3"], **meta))
        out.append(dict(id=g + "-two", kind="two", prompt=it["p12"], answers=it["a3"], **meta))
    return out


def compceleb(path, rng):
    data = json.loads(Path(path).read_text())["data"]
    by_cat = defaultdict(list)
    for i, r in enumerate(data):
        if r["A1"] and r["A2"] and r["Answer"]:
            by_cat[r["category"]].append((i, r))
    out = []
    for cat in sorted(by_cat):
        rows = by_cat[cat]
        for j in sorted(rng.permutation(len(rows))[:PER_CC_CATEGORY]):
            i, r = rows[j]
            g = f"cc-{i}"
            meta = dict(group=g, source="compceleb", category=cat, bridge=r["A1"][0])
            fmt = lambda q: QA_PREFIX + f"Question: {q}\nAnswer:"
            out.append(dict(id=g + "-hop1", kind="hop1", prompt=fmt(r["Q1"]), answers=aliases(r["A1"]), **meta))
            out.append(dict(id=g + "-hop2", kind="hop2", prompt=fmt(r["Q2"]), answers=aliases(r["A2"]), **meta))
            out.append(dict(id=g + "-two", kind="two", prompt=fmt(r["Question"]), answers=aliases(r["Answer"]), **meta))
    return out


def popqa(path, rng):
    with open(path, newline="") as f:
        rows = [r for r in csv.DictReader(f, delimiter="\t")]
    pops = np.array([int(r["s_pop"]) for r in rows])
    cuts = np.quantile(pops, [1 / 3, 2 / 3])
    out = []
    for t, name in enumerate(("rare", "middle", "popular")):
        idx = [i for i, p in enumerate(pops) if (p <= cuts[0] if t == 0 else (p > cuts[1] if t == 2 else cuts[0] < p <= cuts[1]))]
        for i in sorted(rng.permutation(idx)[:POPQA_PER_TERCILE]):
            r = rows[i]
            ans = aliases(json.loads(r["possible_answers"]))
            out.append(dict(id=f"pq-{r['id']}", kind="popqa", group=f"pq-{r['id']}", source="popqa", category=r["prop"],
                            tercile=name, s_pop=int(r["s_pop"]), prompt=QA_PREFIX + f"Question: {r['question']}\nAnswer:",
                            answers=ans))
    return out


def main(data_dir):
    data_dir = Path(data_dir)
    hashes = {k: hashlib.sha256((data_dir / v["file"]).read_bytes()).hexdigest() for k, v in SOURCES.items()}
    rng = np.random.default_rng(20261204)
    items = twohopfact(data_dir / "thf.csv", rng) + compceleb(data_dir / "cc.json", rng) + popqa(data_dir / "popqa.tsv", rng)
    blob = "".join(json.dumps(x, sort_keys=True, ensure_ascii=False) + "\n" for x in items).encode()
    (HERE / "items.jsonl.gz").write_bytes(gzip.compress(blob, mtime=0))
    manifest = dict(sources={k: dict(SOURCES[k], sha256=hashes[k]) for k in SOURCES},
                    items_sha256=hashlib.sha256(blob).hexdigest(),
                    counts={f"{s}/{k}": sum(1 for x in items if x["source"] == s and x["kind"] == k)
                            for s in ("twohopfact", "compceleb", "popqa") for k in ("hop1", "hop2", "two", "popqa")
                            if any(x["source"] == s and x["kind"] == k for x in items)})
    (HERE / "items-manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    print(json.dumps(manifest["counts"], indent=1), manifest["items_sha256"])


if __name__ == "__main__":
    main(sys.argv[1])
