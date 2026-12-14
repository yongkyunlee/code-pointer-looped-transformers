"""Kaggle launcher: four workers (two per T4), then a summary and one evidence ZIP."""
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from zipfile import ZIP_DEFLATED, ZipFile

import torch

import tracing as T

HERE = Path(__file__).resolve().parent
WORK = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else HERE / "local-out"


def summarize(raw):
    fits = [json.loads(p.read_text()) for p in sorted(raw.glob("*.json"))]
    table = {}
    for f in fits:
        table.setdefault(f["arm"], {}).setdefault(str(f["size"]), []).append(
            dict(seed=f["seed"], **{f"hop{h}": f["scores"][str(h)]["exact"] for h in T.TEST_HOPS}))
    cross = {}
    for arm, rows in table.items():
        cross[arm] = None
        for size in sorted(rows, key=int):
            if len(rows[size]) == len(T.SEEDS) and sum(r["hop8"] for r in rows[size]) >= 0.95 * T.TEST_PER_HOP * len(T.SEEDS):
                cross[arm] = int(size)
                break
    ratio = cross["regular"] / cross["looped"] if all(cross.get(a) for a in T.ARMS) else None
    return dict(fits=len(fits), table=table, crossing_hop8_95=cross, ratio_regular_to_looped=ratio)


def main():
    cards = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    print("GPUs", cards, flush=True)
    raw = WORK / "practical-tracing-raw"
    raw.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    devices = [f"cuda:{i % max(1, len(cards))}" for i in range(4)] if cards else ["cpu"] * 2
    procs = []
    for part, dev in enumerate(devices):
        log = open(raw / f"worker-{part}.log", "w")
        procs.append((subprocess.Popen([sys.executable, "-u", str(HERE / "worker.py"), str(raw), str(part),
                                        str(len(devices)), dev], cwd=HERE, stdout=log, stderr=subprocess.STDOUT,
                                       env=dict(os.environ, OMP_NUM_THREADS="2")), log))
    while any(p.poll() is None for p, _ in procs):
        time.sleep(60)
        done = len(list(raw.glob("*-*-*.json")))
        print(f"{done}/{len(T.SEEDS) * len(T.SIZES) * len(T.ARMS)} fits after {round((time.monotonic() - started) / 60)} min",
              flush=True)
    summary = summarize(raw)
    summary.update(seconds=time.monotonic() - started, gpus=cards, torch=torch.__version__, python=platform.python_version(),
                   exits=[p.returncode for p, _ in procs])
    T.dump(WORK / "practical-tracing-summary.json", summary)
    print(json.dumps(dict(crossing=summary["crossing_hop8_95"], ratio=summary["ratio_regular_to_looped"])), flush=True)
    with ZipFile(WORK / "practical-tracing-results.zip", "w", ZIP_DEFLATED) as z:
        for f in sorted(raw.rglob("*")):
            z.write(f, f.relative_to(WORK))
        z.write(WORK / "practical-tracing-summary.json", "practical-tracing-summary.json")
        for f in sorted(HERE.glob("*.py")) + sorted(HERE.glob("*.md")):
            z.write(f, "source/" + f.name)
    print("Evidence", WORK / "practical-tracing-results.zip", flush=True)


if __name__ == "__main__":
    main()
