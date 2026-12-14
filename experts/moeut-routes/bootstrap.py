"""Keep the CUDA 12.1 / Triton 2.3 worker independent of Kaggle's changing image."""

import json
import os
import subprocess
import sys
import tempfile
import time
import traceback
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACKAGES = (
    "torch==2.3.1",
    "triton==2.3.1",
    "numpy==1.26.4",
    "scipy==1.13.1",
    "scikit-learn==1.5.2",
    "wandb==0.18.7",
    "sentencepiece==0.2.1",
    "huggingface-hub==0.36.0",
    "matplotlib==3.9.2",
    "psutil==6.1.0",
    "tqdm==4.67.1",
    "requests==2.32.4",
    "packaging==24.2",
)


def main():
    import torch

    from spec import digest

    cards = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    if len(cards) != 2 or not all("T4" in c for c in cards):
        raise RuntimeError(f"Select GPU T4 ×2 in Kaggle; found {cards}")
    temp = Path(tempfile.mkdtemp(prefix="k1-python-", dir="/kaggle/temp"))
    tool = temp / "tool"
    env = dict(
        os.environ,
        UV_CACHE_DIR=str(temp / "wheels"),
        UV_PYTHON_INSTALL_DIR=str(temp / "interpreters"),
        UV_LINK_MODE="hardlink",
        K1_BOOT_LOG=str(temp / "bootstrap.log"),
    )
    env.pop("PYTHONPATH", None)
    try:
        with (temp / "bootstrap.log").open("w") as log:

            def call(command):
                print("Setup", Path(command[0]).name, " ".join(map(str, command[1:3])), flush=True)
                subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)

            call([sys.executable, "-m", "pip", "install", "--target", str(tool), "uv==0.8.22"])
            uv = str(tool / "bin/uv")
            env_dir = temp / "env"
            call([uv, "venv", "--python", "3.11", str(env_dir)])
            python = str(env_dir / "bin/python")
            call([uv, "pip", "install", "--python", python, *PACKAGES])
        subprocess.run([python, "-u", str(HERE / "launch.py")], env=env, check=True)
    except Exception:
        # Retain setup failures before the measurement subprocess has started.
        started = float(os.environ["K1_START"])
        dt = time.time() - started
        run = dict(status="bootstrap_failed", seconds=dt, cards=cards)
        summary = dict(
            status=run["status"],
            notebook_seconds=dt,
            cards=cards,
            allocated_device_hours=len(cards) * dt / 3600,
            models={},
        )
        dest = Path("/kaggle/working/moeut-routes-results.zip")
        if dest.exists():
            print("Retained previous archive", dest, digest(dest), flush=True)
            raise
        with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("raw/run.json", json.dumps(run))
            z.writestr("summary.json", json.dumps(summary))
            z.writestr("raw/error.log", traceback.format_exc())
            if (temp / "bootstrap.log").exists():
                z.write(temp / "bootstrap.log", "raw/bootstrap.log")
            for p in HERE.iterdir():
                if p.is_file():
                    z.write(p, "source/" + p.name)
        print("K1 BOOTSTRAP FAILED", dest, digest(dest), flush=True)
        raise


if __name__ == "__main__":
    main()
