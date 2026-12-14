"""Execute in the configured Kaggle notebook as a subprocess with the pinned environment."""
import hashlib
import json
import os
import queue
import subprocess
import sys
import tempfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import torch

import corpus
from mcleish import MODELS as LLAMA
from contrasts import MODELS as OTHERS

SOURCE = Path(__file__).resolve().parent
WORK = Path("/kaggle/working")
TEMP = Path("/kaggle/temp")
ARCHIVE = WORK / "trained-depth-sweep-results.zip"


def measure(key, card, raw):
    print(f"START {key} on T4 {card}", flush=True)
    with tempfile.TemporaryDirectory(prefix=f"depth-{key}-", dir=TEMP) as cache:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(card), HF_HOME=cache,
                   HF_HUB_CACHE=str(Path(cache) / "hub"), HF_MODULES_CACHE=str(Path(cache) / "modules"))
        with (raw / f"{key}.log").open("w", buffering=1) as log:
            process = subprocess.Popen([sys.executable, "-u", str(SOURCE / "worker.py"), key, str(raw)],
                                       cwd=SOURCE, env=env, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True)
            for line in process.stdout:
                log.write(line)
                if "it/s]" not in line and len(line.strip()) > 1:
                    print(f"[{key}] {line.strip()[:500]}", flush=True)
            status = process.wait()
    print(f"END {key} exit {status}", flush=True)
    return status


def package(raw, codes, cards, elapsed):
    report = dict(exit_codes=codes, cards=cards, seconds=elapsed, torch=torch.__version__,
                  python=sys.version, source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in sorted(SOURCE.iterdir()) if p.is_file()})
    (raw / "run.json").write_text(json.dumps(report, indent=2))
    pending = ARCHIVE.with_suffix(".tmp")
    with zipfile.ZipFile(pending, "w", zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        for p in sorted(raw.iterdir()):
            if p.is_file() and p.suffix != ".tmp":
                z.write(p, "raw/" + p.name)
        for p in sorted(SOURCE.iterdir()):
            if p.is_file():
                z.write(p, "source/" + p.name)
    pending.replace(ARCHIVE)
    print("ARCHIVE", ARCHIVE.name, hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(), flush=True)


def main():
    cards = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    assert len(cards) == 2 and all("T4" in name for name in cards) and WORK.is_dir(), cards
    start = time.monotonic()
    codes = {}
    jobs = queue.Queue()
    for key in ("llama4", "regular", "llama8", "llama16", "llama32", "huginn",
                "ouro26", "thinking26", "ouro14", "thinking14"):
        jobs.put(key)
    assert jobs.qsize() == len(LLAMA) + len(OTHERS)
    with tempfile.TemporaryDirectory(prefix="depth-rows-", dir=TEMP) as tmp:
        raw = Path(tmp)
        (raw / "corpus.jsonl").write_bytes(corpus.jsonl_bytes())

        def consume(card):
            while True:
                try:
                    key = jobs.get_nowait()
                except queue.Empty:
                    return
                codes[key] = measure(key, card, raw)

        try:
            with ThreadPoolExecutor(2) as pool:
                for future in as_completed([pool.submit(consume, card) for card in (0, 1)]):
                    future.result()
        finally:
            package(raw, codes, cards, time.monotonic() - start)
    # Keep failed-version evidence available in Kaggle's output tab.
    print("COMPLETE" if len(codes) == 10 and all(x == 0 for x in codes.values())
          else "INCOMPLETE: inspect run.json before analysis", flush=True)


if __name__ == "__main__":
    main()
