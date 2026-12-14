"""Run one independent rule per T4 at a time and bundle the raw observations."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
import tempfile
import time
from zipfile import ZIP_DEFLATED, ZipFile

from design import RULES


SOURCE = Path(__file__).resolve().parent
WORK = Path("/kaggle/working")
TEMP = Path("/kaggle/temp")
ARCHIVE = WORK / "regular-layer-choice-results.zip"


def run_rule(rule, card, raw, cache):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(card), HF_HOME=str(cache),
               HF_HUB_CACHE=str(cache / "hub"), HF_MODULES_CACHE=str(cache / "modules"))
    command = [sys.executable, "-u", str(SOURCE / "worker.py"), rule, str(raw)]
    print(f"START {rule} on T4 {card}", flush=True)
    with (raw / f"{rule}.log").open("w", buffering=1) as log:
        with subprocess.Popen(command, env=env, cwd=SOURCE, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True) as process:
            for line in process.stdout:
                log.write(line)
                if line.strip() and "it/s]" not in line:
                    print(f"[{rule}] {line.strip()[:900]}", flush=True)
            code = process.wait()
    print(f"END {rule} exit {code}", flush=True)
    return code


def write_archive(raw, cards, codes, assignments, elapsed):
    sources = sorted(path for path in SOURCE.iterdir() if path.is_file())
    success = set(codes) == set(RULES) and all(code == 0 for code in codes.values())
    status = "complete" if success else "incomplete"
    receipt = dict(status=status, exit_codes=codes, cards=cards, gpu_assignments=assignments,
                   seconds=elapsed, python=sys.version,
                   versions={name: version(name) for name in
                             ("torch", "transformers", "huggingface-hub", "accelerate", "tokenizers")},
                   source_sha256={path.name: sha256(path.read_bytes()).hexdigest() for path in sources})
    (raw / "run.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    pending = ARCHIVE.with_suffix(".tmp")
    with ZipFile(pending, "w", compression=ZIP_DEFLATED, compresslevel=5) as archive:
        for directory, paths in (("source", sources), ("raw", sorted(raw.iterdir()))):
            for path in paths:
                if path.is_file():
                    archive.write(path, f"{directory}/{path.name}")
    pending.replace(ARCHIVE)
    print("ARCHIVE", ARCHIVE.name, ARCHIVE.stat().st_size, sha256(ARCHIVE.read_bytes()).hexdigest(),
          flush=True)
    print(status.upper(), codes, flush=True)


def main():
    import torch

    cards = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    if not WORK.is_dir() or len(cards) != 2 or any("T4" not in card for card in cards):
        raise RuntimeError(f"Expected exactly two T4s on Kaggle, got {cards}")
    # Put the two historical controls on separate cards, then take the next unclaimed rule.
    order = ("llama4", "middle6", "middle1", "middle2", "last2", "last6")
    if set(order) != set(RULES):
        raise ValueError("Worker queue differs from the preregistered rules")
    jobs = Queue()
    for rule in order:
        jobs.put(rule)
    started = time.monotonic()
    codes, assignments = {}, {}
    with tempfile.TemporaryDirectory(dir=TEMP, prefix="layer-choice-") as temp:
        raw = Path(temp) / "raw"
        raw.mkdir()
        cache = Path(temp) / "hf"

        def consume(card):
            while True:
                try:
                    rule = jobs.get_nowait()
                except Empty:
                    return
                assignments[rule] = card
                codes[rule] = run_rule(rule, card, raw, cache)

        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [pool.submit(consume, card) for card in (0, 1)]
                for future in futures:
                    future.result()
        finally:
            # Kaggle can save a failed rule's diagnostic rows along with its traceback.
            write_archive(raw, cards, codes, assignments, time.monotonic() - started)


if __name__ == "__main__":
    main()
