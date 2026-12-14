"""Embed the exact generator and experiment source in an importable Kaggle notebook."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def cell(kind, source):
    result = {"cell_type": kind, "metadata": {}, "source": source.splitlines(True)}
    if kind == "code":
        result.update(execution_count=None, outputs=[])
    return result


def build():
    cells = [
        cell("markdown", "# Frozen Inkling maze depth sweep\n\n"
             "Run on a private Kaggle GPU T4 ×2 notebook with internet enabled. The two "
             "pilot boards select a route-answer format. The frozen prompt is then used "
             "for 160 held-out replies. Each model instance spans both GPUs.\n\n"
             "Download `inkling-results.zip` from the version output to replay the evaluation."),
        cell("code", "from pathlib import Path\nimport subprocess, sys\n"
             "src = Path('/kaggle/temp/inkling-src')\nsrc.mkdir(parents=True, exist_ok=True)"),
    ]
    paths = [ROOT.parent / "data.py", *(ROOT / name for name in
             ("scoring.py", "runtime.py", "report.py", "run.py"))]
    for path in paths:
        cells.append(cell("code", f"%%writefile /kaggle/temp/inkling-src/{path.name}\n" + path.read_text()))
    cells.append(cell("code", "subprocess.run([sys.executable, '-u', 'run.py'], cwd=src, check=True)"))
    notebook = {"nbformat": 4, "nbformat_minor": 4, "cells": cells,
                "metadata": {"kernelspec": {"name": "python3", "language": "python",
                                            "display_name": "Python 3"}}}
    (ROOT / "inkling-maze.ipynb").write_text(json.dumps(notebook, indent=1) + "\n")


if __name__ == "__main__":
    build()
