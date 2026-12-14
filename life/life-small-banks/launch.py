"""Run the gate before two independent T4 workers and archive the raw evidence."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import torch

from audit import summarize
from design import SOURCE, digest, dump
from figure import plot


def run_worker(raw, mode, card=None):
    label = mode if card is None else f"{mode}-card-{card}"
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
               OPENBLAS_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="" if card is None else str(card))
    cmd = [sys.executable, "-u", str(SOURCE / "worker.py"), str(raw), mode]
    if card is not None:
        cmd += ["--card", str(card)]
    with (raw / f"{label}.log").open("w") as log:
        with subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, cwd=SOURCE) as proc:
            for line in proc.stdout:
                log.write(line)
                log.flush()
                print(f"[{label}] {line.rstrip()}", flush=True)
            return proc.wait()


def launch(dest, local):
    started = time.monotonic()
    cards = [] if local else [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    if not local and (not Path("/kaggle/working").is_dir() or len(cards) != 2 or any("T4" not in c for c in cards)):
        raise RuntimeError(f"Select Kaggle GPU T4 ×2; visible hardware: {cards}")
    temp = None if local else "/kaggle/temp"
    if temp:
        Path(temp).mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="life-small-banks-", dir=temp) as tmp:
        root = Path(tmp)
        raw = root / "raw"
        raw.mkdir()
        shutil.copytree(SOURCE, root / "source", ignore=shutil.ignore_patterns("__pycache__"))
        runtime = dict(host=platform.platform(), cpu=platform.machine(), python=sys.version,
                       torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda,
                       cpu_threads_per_worker=2, gpu_names=cards, mode="local" if local else "kaggle",
                       started_utc=datetime.now(timezone.utc).isoformat())
        if not local:
            import matplotlib
            runtime["matplotlib"] = matplotlib.__version__
            smi = subprocess.run(["nvidia-smi", "-q"], capture_output=True, text=True, check=True)
            (raw / "nvidia-smi.txt").write_text(smi.stdout)
        run = dict(runtime=runtime, source_commit=(SOURCE / "REVISION").read_text().strip(),
                   source_sha256={p.relative_to(root / "source").as_posix(): digest(p.read_bytes())
                                  for p in (root / "source").rglob("*") if p.is_file()},
                   matched_exits=[])
        run.update(gate_exit=-1, status="incomplete")
        try:
            run["gate_exit"] = run_worker(raw, "gate")
            if run["gate_exit"]:
                run["status"] = "stopped_at_gate"
            elif local:
                run["status"] = "awaiting_kaggle"
            else:
                with ThreadPoolExecutor(max_workers=2) as pool:
                    futures = [pool.submit(run_worker, raw, "matched", card) for card in (0, 1)]
                    run["matched_exits"] = [f.result() for f in futures]
                if run["matched_exits"] == [0, 0]:
                    run["status"] = "complete"
        except Exception:
            (raw / "launcher-error.log").write_text(traceback.format_exc())
            run["status"] = "stopped_at_gate" if run["gate_exit"] else "incomplete"
            print(traceback.format_exc(), flush=True)
        runtime.update(finished_utc=datetime.now(timezone.utc).isoformat(), seconds=time.monotonic() - started)
        dump(raw / "run.json", run)
        try:
            summary = summarize(root)
            dump(root / "summary.json", summary)
            if run["status"] == "complete":
                plot(summary, root / "life-small-banks.png")
        finally:
            partial = dest.with_suffix(".partial")
            with ZipFile(partial, "w", ZIP_DEFLATED) as z:
                for f in sorted(root.rglob("*")):
                    if f.is_file():
                        z.write(f, f.relative_to(root))
            partial.replace(dest)
            print("Evidence:", dest, digest(dest.read_bytes()), run["status"], flush=True)
        if run["status"] != ("awaiting_kaggle" if local else "complete"):
            raise RuntimeError("Run stopped; inspect the evidence ZIP")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--local-gate", type=Path, metavar="ZIP")
    args = ap.parse_args()
    launch(args.local_gate or Path("/kaggle/working/life-small-banks-results.zip"),
           local=args.local_gate is not None)
