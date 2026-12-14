"""Start two simultaneous workers and package their rows, environment and exact source bytes."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from zipfile import ZIP_DEFLATED, ZipFile

import torch

SOURCE = Path(__file__).resolve().parent
WORK = Path("/kaggle/working")
TEMP = Path("/kaggle/temp")


def measure(model, card, raw):
    with tempfile.TemporaryDirectory(dir=TEMP, prefix=f"hf-{model}-") as cache:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(card), HF_HOME=cache,
                   HF_MODULES_CACHE=str(Path(cache) / "modules"), HF_HUB_CACHE=str(Path(cache) / "hub"))
        with (raw / f"{model}.log").open("w") as log:
            cmd = [sys.executable, "-u", str(SOURCE / "worker.py"), model, str(raw)]
            with subprocess.Popen(cmd, env=env, cwd=SOURCE, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True) as proc:
                for line in proc.stdout:
                    log.write(line)
                    log.flush()
                    if "it/s]" not in line and line.strip():
                        print(f"[{model}] {line.strip()[:700]}", flush=True)
                return proc.wait()


def main():
    cards = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    if not WORK.is_dir() or len(cards) != 2 or any("T4" not in name for name in cards):
        raise RuntimeError(f"Expected a private Kaggle notebook with 2 × T4: {cards}")
    started = time.monotonic()
    with tempfile.TemporaryDirectory(dir=TEMP, prefix="completion-rows-") as tmp:
        raw = Path(tmp)
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = {name: pool.submit(measure, name, card, raw)
                    for card, name in enumerate(("llama4", "regular"))}
            codes = {name: future.result() for name, future in jobs.items()}
        sources = sorted(p for p in SOURCE.iterdir() if p.is_file())
        run = dict(exit_codes=codes, cards=cards, seconds=time.monotonic() - started,
                   source_sha256={p.name: sha256(p.read_bytes()).hexdigest() for p in sources})
        (raw / "run.json").write_text(json.dumps(run, indent=2) + "\n")
        dest = WORK / "sibling-completions-results.zip"
        pending = dest.with_suffix(".tmp")
        with ZipFile(pending, "w", compression=ZIP_DEFLATED, compresslevel=5) as bundle:
            for name, files in (("raw", sorted(raw.iterdir())), ("source", sources)):
                for path in files:
                    bundle.write(path, f"{name}/{path.name}")
        pending.replace(dest)
        print("ARCHIVE", dest.name, dest.stat().st_size, sha256(dest.read_bytes()).hexdigest(), flush=True)
        # Keep a failed worker's traceback and partial rows downloadable in Kaggle Outputs.
        print("COMPLETE" if all(code == 0 for code in codes.values()) else "INCOMPLETE", codes, flush=True)


if __name__ == "__main__":
    main()
