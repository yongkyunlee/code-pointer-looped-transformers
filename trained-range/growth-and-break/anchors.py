"""Extract the three prespecified landmarks from the earlier raw archives."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parent


def extract():
    info={}
    for model,slug in [("ouro","ouro-depth-sweep"),("regular","sibling-completions"),("nanbeige","nanbeige-passes")]:
        path=ROOT.parent/slug/f"{slug}-results.zip"
        evidence={}
        with ZipFile(path) as z:
            if model=="ouro":
                for line in z.open("ouro.jsonl"):
                    r=json.loads(line)
                    if r["kind"]=="trace" and r["prompt_id"]=="F01" and r["seed"]==17 and r["arm"]=="plain":
                        if 4<=r["depth"]<=23:
                            evidence[r["depth"]]=r["top_text"]
                assert all(evidence[d]==" Paris" for d in range(4,23)) and evidence[23]==" the"
            elif model=="regular":
                for line in z.open("raw/regular.jsonl"):
                    r=json.loads(line)
                    if r["id"]=="plain-01":
                        evidence[r["depth"]]=r["completion"]
                assert evidence[1].lstrip().startswith("Paris") and evidence[8].lstrip().startswith("Nice")
            else:
                counts=defaultdict(lambda:dict(exact=0,valid_json=0,total=0))
                for member in ("raw-0.jsonl","raw-1.jsonl"):
                    for line in z.open(member):
                        r=json.loads(line)
                        counts[r["passes"]]["total"]+=1
                        for field in ("exact","valid_json"):
                            counts[r["passes"]][field]+=int(r["scores"][field])
                evidence=dict(counts)
                assert evidence[2]["exact"]==150 and evidence[3]==dict(exact=0,valid_json=0,total=384)
        info[model]=dict(archive=path.name,sha256=sha256(path.read_bytes()).hexdigest(),evidence=evidence)
    return info

if __name__=="__main__":
    path=ROOT/"raw/archived-breaks.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(extract(),indent=2)+"\n")
