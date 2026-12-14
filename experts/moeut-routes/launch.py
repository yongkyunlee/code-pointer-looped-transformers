"""Prepare the release and data, run gates in order, then archive both workers."""

import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from spec import (
    C4_FILE,
    C4_REV,
    HF_REPO,
    HF_REV,
    MODELS,
    RELEASE_REV,
    TOKEN_FILE,
    TRAIN_REV,
    digest,
    verified,
    write_json,
)

HERE = Path(__file__).resolve().parent
WORK = Path("/kaggle/working")
TEMP = Path("/kaggle/temp")


def clone(repo, revision, cache):
    path = cache / repo
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(path),
            "fetch",
            "--quiet",
            "--depth",
            "1",
            "https://github.com/RobertCsordas/" + repo + ".git",
            revision,
        ],
        check=True,
    )
    subprocess.run(["git", "-C", str(path), "checkout", "-q", "--detach", revision], check=True)


def fetch_model(name, cache):
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        HF_REPO, "checkpoints/C4_" + name + ".ckpt", revision=HF_REV, cache_dir=cache / "hf"
    )
    verified(path, MODELS[name][3])
    (cache / f"C4_{name}.ckpt").symlink_to(path)


def prepare(cache, data):
    from huggingface_hub import hf_hub_download

    from corpus import generate

    for repo, rev in (("moeut_training_code", TRAIN_REV), ("moeut", RELEASE_REV)):
        clone(repo, rev, cache)
    token = Path(hf_hub_download(HF_REPO, TOKEN_FILE, revision=HF_REV, cache_dir=cache / "hf"))
    (cache / "tokenizer.model").symlink_to(token)
    shard = hf_hub_download(
        "allenai/c4", C4_FILE, repo_type="dataset", revision=C4_REV, cache_dir=cache / "hf"
    )
    data.mkdir()
    generate(shard, token, data)
    verified(data / "prompts.jsonl", digest(HERE / "prompts.jsonl"))
    for file in ("validation.npy", "fit.jsonl", "lens-check.jsonl"):
        verified(data / file, read_pins()[file])


def read_pins():
    return json.loads((HERE / "data-sha256.json").read_text())


def wave(phase, jobs, raw, cache):
    def worker(job):
        name, card = job
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=str(card),
            PYTHONHASHSEED="1729",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OMP_NUM_THREADS="2",
            TOKENIZERS_PARALLELISM="false",
            WANDB_MODE="disabled",
        )
        with (raw / f"{phase}-{name}.log").open("w") as log:
            command = [
                sys.executable,
                "-u",
                str(HERE / "worker.py"),
                phase,
                name,
                str(raw),
                str(cache),
            ]
            print("Starting", phase, name, "on T4", card, flush=True)
            proc = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
            print("Finished", phase, name, "exit", proc.returncode, flush=True)
            return proc.returncode

    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        return all(code == 0 for code in list(pool.map(worker, jobs)))


def pack(root):
    dest = WORK / "moeut-routes-results.zip"
    partial = dest.with_suffix(".partial")
    with ZipFile(partial, "w", compression=ZIP_DEFLATED, compresslevel=2, allowZip64=True) as z:
        for path in sorted(root.rglob("*")):
            if path.is_file():
                z.write(path, path.relative_to(root))
        for path in sorted(HERE.iterdir()):
            if path.is_file() and path.suffix in (".py", ".md", ".json", ".jsonl"):
                z.write(path, "source/" + path.name)
    partial.replace(dest)
    print("Archive", dest.name, dest.stat().st_size, digest(dest), flush=True)


def main():
    import torch

    from audit import audit
    from corpus import read_rows
    from figures import render

    started = float(os.environ.get("K1_START", time.time()))
    TEMP.mkdir(exist_ok=True)
    cards = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    if not WORK.exists() or len(cards) != 2 or not all("T4" in c for c in cards):
        raise RuntimeError(f"Select Kaggle GPU T4 ×2; found {cards}")
    previous = list(Path("/kaggle/input").rglob("moeut-routes-results.zip"))
    if previous:
        from recovery import recover
        if len(previous) != 1:
            raise ValueError("Expected a single prior K1 archive")
        recover(previous[0], cards, started)
        return
    with tempfile.TemporaryDirectory(dir=TEMP, prefix="moeut-run-") as where:
        cache = Path(where) / "cache"
        root = Path(where) / "bundle"
        raw = root / "raw"
        cache.mkdir()
        raw.mkdir(parents=True)
        if os.environ.get("K1_BOOT_LOG"):
            shutil.copyfile(os.environ["K1_BOOT_LOG"], raw / "bootstrap.log")
        run = dict(
            status="setup_failed",
            cards=cards,
            python=platform.python_version(),
            start_unix=started,
            source_sha256={p.name: digest(p) for p in HERE.iterdir() if p.is_file()},
            packages={
                p.metadata["Name"]: p.version
                for p in importlib.metadata.distributions()
                if p.metadata["Name"]
            },
        )
        try:
            with (raw / "nvidia-smi.log").open("w") as log:
                subprocess.run(["nvidia-smi"], stdout=log, stderr=subprocess.STDOUT, check=True)
            prepare(cache, raw / "data")
            fetch_model("44M", cache)
            run["status"] = "stopped_at_gate"
            if wave("gate", [("44M", 0)], raw, cache):
                run["status"] = "setup_failed"
                jobs = [("244M", 0), ("1040M", 1)]
                for name, _ in jobs:
                    fetch_model(name, cache)
                run["status"] = "stopped_at_gate"
                if wave("gate", jobs, raw, cache):
                    run.update(status="gates_passed", seconds=time.time() - started)
                    write_json(raw / "run.json", run)
                    audit(raw, root)
                    pack(root)
                    run["status"] = "complete" if wave("main", jobs, raw, cache) else "main_failed"
        except Exception:
            (raw / "launcher-error.log").write_text(traceback.format_exc())
        finally:
            run["seconds"] = time.time() - started
            write_json(raw / "run.json", run)
            try:
                summary = audit(raw, root)
                if (raw / "data/prompts.jsonl").exists():
                    render(summary, root, read_rows(raw / "data/prompts.jsonl"))
            except Exception:
                run["status"] = "audit_failed"
                (raw / "audit-error.log").write_text(traceback.format_exc())
            # Include analysis and rendering in allocated time; final ZIP I/O and
            # Kaggle queue/teardown are outside this observable interval.
            run["seconds"] = time.time() - started
            write_json(raw / "run.json", run)
            if (root / "summary.json").exists():
                s = json.loads((root / "summary.json").read_text())
                s.update(
                    status=run["status"],
                    notebook_seconds=run["seconds"],
                    allocated_device_hours=2 * run["seconds"] / 3600,
                )
                write_json(root / "summary.json", s)
            pack(root)
            print("K1 STATUS", run["status"], flush=True)


if __name__ == "__main__":
    main()
