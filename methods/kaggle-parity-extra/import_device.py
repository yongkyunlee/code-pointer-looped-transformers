"""Import immutable Kaggle attempt receipts and select complete model workers for the audit."""
import argparse
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
import json
import subprocess

HERE = Path(__file__).resolve().parent
INPUTS = ("worker.py", "launch.py", "models.json", "prompts.json", "archive-references.json",
          "packages.json", "constraints.json", "PREREGISTRATION.md")


def store(dest, data):
    if dest.exists():
        if dest.read_bytes() != data:
            raise ValueError(f"Conflicting measurement: {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    pending = dest.with_suffix(".importing")
    pending.write_bytes(data)
    pending.replace(dest)


def source_at(name, ref):
    if not ref:
        return (HERE/name).read_bytes()
    return subprocess.check_output(["git","show",f"{ref}:experiments/loop-transformer/kaggle-parity-extra/{name}"],cwd=HERE)


def take(path, version, version_id, seconds, ref):
    raw = HERE/"raw"
    attempt = raw/"kaggle-versions"/f"v{version}"
    archive_sha = sha256(path.read_bytes()).hexdigest()
    with ZipFile(path) as z:
        run = json.loads(z.read("raw/kaggle-run.json"))
        for name in INPUTS:
            data = source_at(name,ref)
            assert sha256(data).hexdigest() == run["source_sha256"][name], name
            if name.endswith(".py"):
                store(attempt/name,data)
            else:
                assert data == (HERE/name).read_bytes(), f"Changed frozen input {name}"
        cards = run["cards"]
        assert len(cards)==2 and all("T4" in c for c in cards)
        assert seconds >= run["seconds"] and set(run["workers"]) <= {"huginn","parcae","nanbeige","dory"}
        for member in z.namelist():
            p=Path(member)
            if p.is_absolute() or ".." in p.parts:
                raise ValueError(member)
            if member == "raw/kaggle-run.json":
                continue
            if p.parts[:2] == ("raw","kaggle-logs") and len(p.parts)==3:
                dest=attempt/"logs"/p.name
            elif p.parts[:2] == ("raw","kaggle") and len(p.parts)>=4:
                model=p.parts[2]
                dest=raw.joinpath(*p.parts[1:]) if run["workers"][model]=="complete" else attempt.joinpath(*p.parts[2:])
            else:
                raise ValueError(member)
            store(dest,z.read(member))
    run.update(version=version,version_id=version_id,version_seconds=seconds,archive_sha256=archive_sha,source_ref=ref)
    store(attempt/"run.json",(json.dumps(run,indent=2)+"\n").encode())
    versions=sorted((json.loads(f.read_text()) for f in attempt.parent.glob("v*/run.json")),key=lambda r:r["version"])
    chosen={}
    for v in versions:
        for model,status in v["workers"].items():
            if status=="complete":
                assert model not in chosen, f"Duplicate completed workers for {model}"
                chosen[model]=v["version"]
    duration=sum(v["version_seconds"] for v in versions)
    timing=dict(cards=cards,versions=[{k:v[k] for k in ("version","version_id","version_seconds","seconds",
                "device_hours","archive_sha256","workers","source_ref")} for v in versions],
                selected_version=chosen, seconds=duration, notebook_hours=duration/3600,
                device_hours=sum(len(v["cards"])*v["version_seconds"] for v in versions)/3600,
                worker_timer_device_hours=sum(v["device_hours"] for v in versions))
    pending=raw/"kaggle-run.tmp"
    pending.write_text(json.dumps(timing,indent=2)+"\n")
    pending.replace(raw/"kaggle-run.json")
    print(version,run["workers"],archive_sha)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("zip",type=Path)
    p.add_argument("--version",type=int,required=True)
    p.add_argument("--version-id",type=int,required=True)
    p.add_argument("--version-seconds",type=float,required=True)
    p.add_argument("--source-ref",required=True)
    a=p.parse_args()
    take(a.zip,a.version,a.version_id,a.version_seconds,a.source_ref)
