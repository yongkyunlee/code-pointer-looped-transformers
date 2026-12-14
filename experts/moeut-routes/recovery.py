"""Resume R2 from the exact first Kaggle version. Retain the failed run and sources."""

import json
import os
import shutil
import subprocess
import tempfile
import time
import traceback
from pathlib import Path
from zipfile import ZipFile

from spec import HF_REPO, HF_REV, TOKEN_FILE, TOKEN_SHA, TRAIN_REV, digest, verified, write_json

FIRST_SHA = "a77bd61fa827c32ca1ade3ad777f076d27ff257e40e77fe520aadb95306c582f"


def recover(previous, cards, started):
    from huggingface_hub import hf_hub_download
    from audit import audit, gate_summary
    from corpus import read_rows
    from figures import render
    from launch import HERE, TEMP, clone, fetch_model, pack, wave

    verified(previous, FIRST_SHA)
    with tempfile.TemporaryDirectory(dir=TEMP, prefix="k1-freeze-") as temp:
        root = Path(temp) / "bundle"
        cache = Path(temp) / "cache"
        cache.mkdir()
        raw = root / "raw"
        with ZipFile(previous) as archive:
            for name in archive.namelist():
                if name.startswith("raw/"):
                    archive.extract(name, root)
                elif name.startswith("source/"):
                    source = root / "first-version" / name
                    source.parent.mkdir(parents=True, exist_ok=True)
                    source.write_bytes(archive.read(name))
        first = json.loads((raw / "run.json").read_text())
        history = raw / "first-version"
        history.mkdir()
        shutil.copy2(raw / "run.json", history / "run.json")
        for name, expected in first["source_sha256"].items():
            verified(root / "first-version/source" / name, expected)
        run = dict(first, cards=cards, status="recovery_failed", previous_sha256=FIRST_SHA,
                   previous_seconds=first["seconds"], recovery_start_unix=started,
                   source_sha256={p.name: digest(p) for p in HERE.iterdir() if p.is_file()})
        try:
            if not all(gate_summary(raw / name)["passed"] for name in ("44M","244M","1040M")):
                raise ValueError("Prior native gate failed")
            if not all((raw / m / "routes-ok.json").exists() for m in ("244M", "1040M")):
                raise ValueError("Incomplete prior route measurements")
            for name in ("244M", "1040M"):
                old = history / name
                old.mkdir()
                for file in ("eligibility.json", "main-ok.json", "main-failure.json", "freeze.jsonl"):
                    path = raw / name / file
                    if path.exists():
                        path.replace(old / file)
            shutil.copyfile(os.environ["K1_BOOT_LOG"], raw / "freeze-bootstrap.log")
            with (raw / "freeze-nvidia-smi.log").open("w") as log:
                subprocess.run(["nvidia-smi"], stdout=log, check=True)
            clone("moeut_training_code", TRAIN_REV, cache)
            token = hf_hub_download(HF_REPO, TOKEN_FILE, revision=HF_REV, cache_dir=cache / "hf")
            (cache / "tokenizer.model").symlink_to(verified(token, TOKEN_SHA))
            jobs = [("244M", 0), ("1040M", 1)]
            for name, _ in jobs:
                fetch_model(name, cache)
            if not wave("freeze", jobs, raw, cache):
                raise RuntimeError("A freeze worker failed")
            for name, _ in jobs:
                recovered = json.loads((raw / name / "eligibility.json").read_text())
                original = json.loads((history / name / "eligibility.json").read_text())
                if [k for k in recovered] != [k for k in original] or any(
                    [r["ids"] for r in recovered[t]] != [r["ids"] for r in original[t]]
                    for t in original
                ):
                    raise ValueError("Recovery clean task items differ from version 1")
            run["status"] = "complete"
        except Exception:
            (raw / "recovery-error.log").write_text(traceback.format_exc())
        def record_time():
            run["recovery_seconds"] = time.time() - started
            run["seconds"] = first["seconds"] + run["recovery_seconds"]
            write_json(raw / "run.json", run)
        record_time()
        try:
            summary = audit(raw, root)
            render(summary, root, read_rows(raw / "data/prompts.jsonl"))
            record_time()
            summary.update(notebook_seconds=run["seconds"], allocated_device_hours=2*run["seconds"]/3600)
            write_json(root / "summary.json", summary)
        except Exception:
            run["status"] = "audit_failed"
            record_time()
            (raw / "recovery-audit-error.log").write_text(traceback.format_exc())
        pack(root)
        print("K1 STATUS", run["status"], flush=True)
