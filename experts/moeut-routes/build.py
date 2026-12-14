"""Build a self-contained private Kaggle notebook from K1 sources."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = (
    "bootstrap.py",
    "spec.py",
    "corpus.py",
    "moeut_loader.py",
    "route_hooks.py",
    "measure.py",
    "freeze_tasks.py",
    "worker.py",
    "launch.py",
    "recovery.py",
    "audit.py",
    "figures.py",
    "PREREGISTRATION.md",
    "prompts.jsonl",
    "data-sha256.json",
    "kernel-metadata.json",
)
SETUP = """import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

started = time.time()
temp = Path("/kaggle/temp")
temp.mkdir(exist_ok=True)
src = Path(tempfile.mkdtemp(dir=temp, prefix="k1-source-"))
env = dict(os.environ, K1_START=str(started), HF_HUB_DISABLE_XET="1",
           PYTHONHASHSEED="1729", MPLBACKEND="Agg",
           OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
"""


def build():
    cells = []

    def add(kind, body):
        cell = dict(
            id=f"moeut-{len(cells)}", cell_type=kind, metadata={}, source=body.splitlines(True)
        )
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    add(
        "markdown",
        "# MoEUT expert routes\n\nPrivate K1 experiment. Select **GPU T4 ×2** and enable Internet. "
        "Run all cells. Download `/kaggle/working/moeut-routes-results.zip` even if the gate stops.",
    )
    add("code", SETUP)
    for name in FILES:
        add("code", f"(src / {name!r}).write_bytes({(HERE / name).read_bytes()!r})")
    add(
        "code",
        'subprocess.run([sys.executable, "-u", str(src / "bootstrap.py")], check=True, env=env)',
    )
    nb = dict(
        nbformat=4,
        nbformat_minor=5,
        cells=cells,
        metadata={
            "kernelspec": {"language": "python", "display_name": "Python 3", "name": "python3"},
            "kaggle": {
                "isInternetEnabled": True,
                "isGpuEnabled": True,
                "language": "python",
                "sourceType": "notebook",
            },
        },
    )
    (HERE / "moeut-routes.ipynb").write_text(json.dumps(nb, indent=1) + "\n")


if __name__ == "__main__":
    build()
