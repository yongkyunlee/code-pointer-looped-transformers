"""Kaggle launcher for P2: a short smoke pass per GPU, then the full sweep, then one evidence ZIP."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from zipfile import ZIP_DEFLATED, ZipFile

import torch

HERE = Path(__file__).resolve().parent
WORK = Path("/kaggle/working")
PLAN = {0: ["ouro14", "ouro26", "regular", "qwen", "llama32"], 1: ["huginn", "llama4"]}
# "all" is the first P2 run. "thf3" reruns TwoHopFact alone with the 3-shot cloze prefix.
VARIANTS = {"all": dict(suffix="", worker=[]),
            "thf3": dict(suffix="-thf3", worker=["--sources", "twohopfact", "--thf-shots", "3"])}


def run(out, card, models, extra=()):
    log = out / f"gpu{card}.log"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(card), TOKENIZERS_PARALLELISM="false")
    with log.open("w") as f:
        return subprocess.Popen([sys.executable, "-u", str(HERE / "worker.py"), str(out), *models, *extra],
                                cwd=HERE, env=env, stdout=f, stderr=subprocess.STDOUT)


def phase(out, extra=()):
    out.mkdir(parents=True, exist_ok=True)
    procs = [run(out, c, m, extra) for c, m in PLAN.items()]
    started = time.monotonic()
    while any(p.poll() is None for p in procs):
        time.sleep(60)
        done = sorted(p.stem for p in out.glob("*.json"))
        errs = sorted(p.name for p in out.glob("*.error.txt"))
        tails = {c: (out / f"gpu{c}.log").read_text().splitlines()[-1:] for c in PLAN}
        print(f"[{out.name} {round((time.monotonic() - started) / 60)} min] done={done} errors={errs} tails={tails}",
              flush=True)
    return sorted(out.glob("*.error.txt"))


def items():
    """Rebuild the frozen panel from the pinned sources and check it against the local build."""
    import hashlib, urllib.request
    import prepare
    expected = json.loads((HERE / "items-manifest.json").read_text())
    data = Path("/kaggle/temp/two-hop-data")
    data.mkdir(parents=True, exist_ok=True)
    for key, spec in prepare.SOURCES.items():
        target = data / spec["file"]
        if not target.exists():
            urllib.request.urlretrieve(spec["url"], target)
        got = hashlib.sha256(target.read_bytes()).hexdigest()
        if got != expected["sources"][key]["sha256"]:
            raise RuntimeError(f"{key} download differs: {got}")
    (HERE / "items-manifest.json").rename(HERE / "items-manifest.expected.json")
    prepare.main(data)
    built = json.loads((HERE / "items-manifest.json").read_text())["items_sha256"]
    if built != expected["items_sha256"]:
        raise RuntimeError(f"Rebuilt items differ: {built} != {expected['items_sha256']}")
    print("items verified", built, flush=True)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=sorted(VARIANTS), default="all")
    variant = VARIANTS[ap.parse_args().variant]
    tag, wargs = variant["suffix"], variant["worker"]
    items()
    cards = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    print("GPUs", cards, "free GiB", round(shutil.disk_usage("/kaggle/temp").free / 2**30, 1), flush=True)
    if len(cards) != 2:
        raise RuntimeError("Select GPU T4 x2")
    smoke = WORK / f"two-hop-smoke{tag}"
    errs = phase(smoke, ["--limit", "6", *wargs])
    if errs:
        for e in errs:
            print(e.name, e.read_text(), flush=True)
        raise RuntimeError("Smoke pass failed; full sweep not started")
    full = WORK / f"two-hop-raw{tag}"
    errs = phase(full, wargs)
    for e in errs:
        print(e.name, e.read_text(), flush=True)
    with ZipFile(WORK / f"two-hop-facts-results{tag}.zip", "w", ZIP_DEFLATED) as z:
        for d in (smoke, full):
            for f in sorted(d.rglob("*")):
                z.write(f, f.relative_to(WORK))
        for f in sorted(HERE.iterdir()):
            if f.is_file():
                z.write(f, "source/" + f.name)
    print("Evidence", WORK / f"two-hop-facts-results{tag}.zip", "errors", [e.name for e in errs], flush=True)


if __name__ == "__main__":
    main()
