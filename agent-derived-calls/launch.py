"""Run A5 on two T4s: one model queue per GPU, each part with a reserved time budget, then zip the rows."""
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import torch

HERE = Path(__file__).resolve().parent
WORK = Path("/kaggle/working")
# Each job: (script, model, {part: hours}, extra args). ops first: it is the new test; chain overlaps A2's m = 0.
RUNS = {
    "main": (3.8, "agent-derived-calls", {
        0: [("worker.py", "ouro14", dict(ops=0.9, chain=0.8), []), ("worker.py", "r4", dict(ops=0.5, chain=0.5), []),
            ("worker.py", "regular", dict(ops=0.25, chain=0.25), [])],
        1: [("worker.py", "ouro26", dict(ops=1.6, chain=1.4), []), ("worker.py", "qwen", dict(ops=0.25, chain=0.25), [])],
    }),
    # Both jobs ran out of T4 memory in the first runs: Ouro-2.6B in A5, Huginn in the A1-A4 validation.
    "rerun": (3.2, "agent-reruns", {
        0: [("worker.py", "ouro26", dict(ops=1.6, chain=1.4), ["--outer"])],
        1: [("ae_worker.py", "huginn", dict(a2=3.0), [])],
    }),
}


def queue(card, jobs, out, end):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(card), TOKENIZERS_PARALLELISM="false",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    log = (out / f"gpu{card}.log").open("a")
    for i, (script, model, budget, extra) in enumerate(jobs):
        later = sum(sum(b.values()) for _, _, b, _ in jobs[i + 1:]) * 3600
        deadline = end - later
        if time.time() > deadline:
            log.write(f"skip {model}: no time left\n")
            continue
        args = [sys.executable, "-u", str(HERE / script), str(out), model, "--exps", ",".join(budget),
                "--budgets", ",".join(f"{k}={v}" for k, v in budget.items()), "--deadline", str(deadline), *extra]
        log.write(f"start {model} {time.strftime('%H:%M:%S')} deadline in {round((deadline - time.time()) / 60)} min\n")
        log.flush()
        subprocess.run(args, cwd=HERE, env=env, stdout=log, stderr=subprocess.STDOUT)
        log.write(f"end {model} {time.strftime('%H:%M:%S')}\n")
        log.flush()


def main():
    hours, name, queues = RUNS["rerun" if "--rerun" in sys.argv else "main"]
    cards = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    print("GPUs", cards, "free GiB", round(shutil.disk_usage("/kaggle/temp").free / 2**30, 1), flush=True)
    if len(cards) != 2:
        raise RuntimeError("Select GPU T4 x2")
    out = WORK / f"{name}-raw"
    out.mkdir(parents=True, exist_ok=True)
    end = time.time() + hours * 3600
    threads = [threading.Thread(target=queue, args=(c, jobs, out, end)) for c, jobs in queues.items()]
    for t in threads:
        t.start()
    started = time.monotonic()
    while any(t.is_alive() for t in threads):
        time.sleep(300)
        sizes = {p.name: p.stat().st_size // 1024 for p in sorted(out.glob("*.jsonl"))}
        tails = {c: (out / f"gpu{c}.log").read_text().splitlines()[-1:] for c in queues}
        print(f"[{round((time.monotonic() - started) / 60)} min] KiB={sizes} tails={tails}", flush=True)
    with ZipFile(WORK / f"{name}-results.zip", "w", ZIP_DEFLATED) as z:
        for f in sorted(out.rglob("*")):
            z.write(f, f.relative_to(WORK))
        for f in sorted(HERE.iterdir()):
            if f.is_file():
                z.write(f, "source/" + f.name)
    print("Evidence", WORK / f"{name}-results.zip", flush=True)


if __name__ == "__main__":
    main()
