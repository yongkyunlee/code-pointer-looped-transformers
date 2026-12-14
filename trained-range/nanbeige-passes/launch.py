"""Kaggle-only launcher. Keep a diagnostic archive even if a setup or gate step fails."""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import traceback
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

SRC = Path(__file__).resolve().parent
TEMP = Path("/kaggle/temp")
WORK = Path("/kaggle/working")
DEPS = ["transformers==4.45.1", "tokenizers==0.20.3", "huggingface-hub==0.36.0",
        "accelerate==1.10.1", "sentencepiece==0.2.1", "safetensors==0.6.2"]


def main():
    start = time.monotonic()
    out = Path(tempfile.mkdtemp(prefix="passes-evidence-", dir=TEMP))
    lib = Path(tempfile.mkdtemp(prefix="passes-libs-", dir=TEMP))
    env = dict(os.environ, HF_HOME=str(TEMP / "passes-hf"), HF_HUB_CACHE=str(TEMP / "passes-hf/hub"),
               HF_HUB_DISABLE_XET="1", HF_HUB_DOWNLOAD_TIMEOUT="150", TOKENIZERS_PARALLELISM="false",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", PYTHONDONTWRITEBYTECODE="1",
               PYTHONPATH=os.pathsep.join([str(lib), str(SRC), os.environ.get("PYTHONPATH", "")]))
    run = {"sources": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in SRC.iterdir() if p.is_file()},
           "deps": DEPS, "torch": torch.__version__, "python": sys.version, "cuda": torch.version.cuda}
    try:
        cards = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        run["cards"] = cards
        if len(cards) != 2 or any("T4" not in card for card in cards):
            raise RuntimeError(f"Two Tesla T4 GPUs required, found {cards}")
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--no-input", "-q",
                        "--target", str(lib), *DEPS], check=True)
        def worker(shard):
            with (out / f"worker-{shard}.log").open("w", buffering=1) as log:
                process = subprocess.Popen([sys.executable, "-u", str(SRC / "worker.py"), str(shard), str(out)],
                                           env=dict(env, CUDA_VISIBLE_DEVICES=str(shard)),
                                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                for line in process.stdout:
                    log.write(line)
                    if any(term in line for term in ("MEASURED", "REFERENCE", "Error", "Traceback")):
                        print(f"[{shard}] {line.rstrip()[:600]}", flush=True)
                status = process.wait()
                if status:
                    (out / f"failed-{shard}").touch()
                return status

        with ThreadPoolExecutor(max_workers=2) as pool:
            run["statuses"] = list(pool.map(worker, (0, 1)))
        if any(run["statuses"]):
            raise RuntimeError(f"Worker exit codes {run['statuses']}")
        run["complete"] = True
    except Exception:
        run["complete"] = False
        run["diagnostic"] = traceback.format_exc()
        print(run["diagnostic"], flush=True)
    run["seconds"] = time.monotonic() - start
    (out / "run.json").write_text(json.dumps(run, indent=2))
    archive = WORK / "nanbeige-passes-results.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=4) as z:
        for p in sorted(out.rglob("*")):
            if p.is_file() and p.suffix != ".lock":
                z.write(p, str(p.relative_to(out)))
        for p in sorted(SRC.iterdir()):
            if p.is_file():
                z.write(p, "source/" + p.name)
    print("Archive complete", archive.stat().st_size, "bytes; measurement complete =", run["complete"], flush=True)


if __name__ == "__main__":
    main()
