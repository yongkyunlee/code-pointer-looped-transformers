"""Pack source and the frozen protocol into a standalone Kaggle notebook."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = ("PREREGISTRATION.md", "task_suite.py", "w6_tasks.py", "model.py",
         "reference_audit.py", "worker.py", "launch.py", "audit.py", "figure.py")


def build():
    cells = []

    def add(kind, text):
        cell = {"cell_type": kind, "id": f"nanbeige-{len(cells)}", "metadata": {},
                "source": text.splitlines(keepends=True)}
        if kind == "code":
            cell.update(outputs=[], execution_count=None)
        cells.append(cell)

    add("markdown", "# Nanbeige Passes\n\nThe same 384 courier prompts at one through four passes. Run in a private notebook with two Tesla T4s and internet access. The final cell writes the results archive.")
    add("code", """import sys, tempfile, subprocess
from pathlib import Path
src = Path(tempfile.mkdtemp(dir="/kaggle/temp", prefix="nanbeige-source-"))""".replace('src =', 'Path("/kaggle/temp").mkdir(exist_ok=True)\nsrc ='))
    for name in FILES:
        add("code", f"(src / {name!r}).write_bytes({(HERE / name).read_bytes()!r})")
    add("code", 'subprocess.run([sys.executable, "-u", str(src / "launch.py")], check=True)')
    notebook = {"nbformat": 4, "nbformat_minor": 5, "metadata": {
        "kernelspec": {"name": "python3", "language": "python", "display_name": "Python 3"}}, "cells": cells}
    (HERE / "nanbeige-passes.ipynb").write_text(json.dumps(notebook, indent=1) + "\n")


if __name__ == "__main__":
    build()
