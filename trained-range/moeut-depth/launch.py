"""Prepare pinned K1 assets, gate both GPUs, then run the depth sweep."""
import importlib.metadata
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import torch
from k1_launch import fetch_model, prepare, wave
from spec import digest, verified, write_json

HERE = Path(__file__).resolve().parent
JOBS = [("244M", 0), ("1040M", 1)]


def main():
    cards = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    if len(cards) != 2 or not all("T4" in card for card in cards):
        raise RuntimeError(f"Expected two T4s, found {cards}")
    started = float(os.environ["K1_START"])
    work = Path("/kaggle/working")
    temp = Path(tempfile.mkdtemp(dir="/kaggle/temp", prefix="depth-"))
    cache, raw = temp / "cache", temp / "raw"
    cache.mkdir()
    raw.mkdir()
    run = dict(status="setup_failed", cards=cards, start=started, python=platform.python_version(),
               torch=torch.__version__, cuda=torch.version.cuda,
               triton=importlib.metadata.version("triton"),
               packages={d.metadata["Name"]: d.version for d in importlib.metadata.distributions()
                         if d.metadata["Name"]}, source_sha256={p.name:digest(p) for p in HERE.iterdir()
                                                               if p.is_file()})
    try:
        shutil.copyfile(os.environ["K1_BOOT_LOG"], raw / "bootstrap.log")
        (raw / "nvidia-smi.txt").write_bytes(subprocess.check_output(["nvidia-smi"]))
        verified(HERE / "growth-prompts.jsonl", "dd2590f9eab486ef7ce602ce034afcc55c867684e86b2e82e8915c605732bbe9")
        verified(HERE / "prompts.py", "7ecf191074bc8d58299ca6e3ddfac88100bf3938eba3c8a2a02a5984d365e5fd")
        prepare(cache, raw / "data")
        for name, _ in JOBS:
            fetch_model(name, cache)
        run["status"] = "stopped_at_gate"
        if wave("gate", JOBS, raw, cache):
            run["status"] = "main_failed"
            if wave("main", JOBS, raw, cache):
                run["status"] = "complete"
    except Exception:
        (raw / "launcher-error.log").write_text(traceback.format_exc())
    finally:
        run["end"] = time.time()
        write_json(raw / "run.json", run)
        dest = work / "moeut-depth-results.zip"
        with ZipFile(dest.with_suffix(".partial"), "w", ZIP_DEFLATED, compresslevel=2) as z:
            for p in sorted(raw.rglob("*")):
                if p.is_file():
                    z.write(p, p.relative_to(temp))
            for p in sorted(HERE.iterdir()):
                if p.is_file():
                    z.write(p, "source/" + p.name)
        dest.with_suffix(".partial").replace(dest)
        print("Depth archive", run["status"], digest(dest), dest.stat().st_size, flush=True)
    if run["status"] != "complete":
        # Kaggle must save the diagnostic ZIP even when a worker stops.
        print("Inspect archived logs before retrying.", flush=True)


if __name__ == "__main__":
    main()
