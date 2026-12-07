"""Kaggle launcher for A1-A4: two GPU queues, time-budgeted, one evidence ZIP at the end."""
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
TOTAL_HOURS = 10.3
# (model, {experiment: reserved hours}) in run order per GPU.
QUEUES = {
    0: [("ouro14", dict(a1=1.4, a2=1.4, a3=1.6)), ("r4", dict(a1=0.8, a2=0.8, a3=0.6)),
        ("regular", dict(a1=0.35, a2=0.35, a3=0.35)), ("qwen", dict(a1=0.35, a2=0.35, a3=0.35))],
    1: [("ouro26", dict(a1=1.8, a2=1.8, a3=2.0)), ("huginn", dict(a1=1.2, a2=2.0))],
}


def queue(card, jobs, out, end):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(card), TOKENIZERS_PARALLELISM="false")
    log = (out / f"gpu{card}.log").open("a")
    for i, (model, budget) in enumerate(jobs):
        later = sum(sum(b.values()) for _, b in jobs[i + 1:]) * 3600
        deadline = end - later
        if time.time() > deadline:
            log.write(f"skip {model}: no time left\n")
            continue
        args = [sys.executable, "-u", str(HERE / "worker.py"), str(out), model, "--exps", ",".join(budget),
                "--budgets", ",".join(f"{k}={v}" for k, v in budget.items()), "--deadline", str(deadline)]
        log.write(f"start {model} {time.strftime('%H:%M:%S')} deadline in {round((deadline - time.time()) / 60)} min\n")
        log.flush()
        subprocess.run(args, cwd=HERE, env=env, stdout=log, stderr=subprocess.STDOUT)
        log.write(f"end {model} {time.strftime('%H:%M:%S')}\n")
        log.flush()


def main():
    cards = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    print("GPUs", cards, "free GiB", round(shutil.disk_usage("/kaggle/temp").free / 2**30, 1), flush=True)
    if len(cards) != 2:
        raise RuntimeError("Select GPU T4 x2")
    out = WORK / "agent-episodes-raw"
    out.mkdir(parents=True, exist_ok=True)
    end = time.time() + TOTAL_HOURS * 3600
    import threading
    threads = [threading.Thread(target=queue, args=(c, jobs, out, end)) for c, jobs in QUEUES.items()]
    for t in threads:
        t.start()
    started = time.monotonic()
    while any(t.is_alive() for t in threads):
        time.sleep(300)
        sizes = {p.name: p.stat().st_size // 1024 for p in sorted(out.glob("*.jsonl"))}
        tails = {c: (out / f"gpu{c}.log").read_text().splitlines()[-1:] for c in QUEUES}
        print(f"[{round((time.monotonic() - started) / 60)} min] KiB={sizes} tails={tails}", flush=True)
    with ZipFile(WORK / "agent-episodes-results.zip", "w", ZIP_DEFLATED) as z:
        for f in sorted(out.rglob("*")):
            z.write(f, f.relative_to(WORK))
        for f in sorted(HERE.iterdir()):
            if f.is_file():
                z.write(f, "source/" + f.name)
    print("Evidence", WORK / "agent-episodes-results.zip", flush=True)


if __name__ == "__main__":
    main()
