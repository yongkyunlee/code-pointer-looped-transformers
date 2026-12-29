"""Build stopping-rule-space.ipynb from the first run's notebook code. This script performs no inference."""
import importlib.util
import json
from pathlib import Path
import sys
from textwrap import dedent

HERE = Path(__file__).resolve().parent
FIRST = HERE.parent / "stopping-rule"
sys.path.insert(0, str(HERE.parents[1] / "common"))
from build_notebook import SETUP, cell

SOURCES = {"worker.py": FIRST, "prepare.py": HERE, "corpus.jsonl": HERE, "PREREGISTRATION.md": HERE, "build.py": HERE}


def swap(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


def build():
    spec = importlib.util.spec_from_file_location("first_build", FIRST / "build.py")
    first = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(first)
    launch = swap(first.LAUNCH, '("huginn", "retro8", "ouro", "retro4", "dense")', '("retro8", "ouro", "retro4", "dense")')
    launch = swap(launch, "stopping-rule-results.zip", "stopping-rule-space-results.zip")
    # A fresh session folder for every attempt, as in the first run.
    setup = swap(SETUP, 'src = temp / "loop-source"', 'import tempfile\ntemp.mkdir(parents=True, exist_ok=True)\n'
                 'session = Path(tempfile.mkdtemp(dir=temp))\nsrc = session / "src"')
    setup = swap(setup, 'out = work / "results"', 'out = session / "results"')
    cells = [cell("markdown", "# Stopping rule, scored after the space\n\nSelect **GPU T4 x2** and turn Internet on, "
                  "then run all cells. Download `stopping-rule-space-results.zip` from the output."),
             cell("code", dedent(setup).strip())]
    cells += [cell("code", f"(src / {name!r}).write_bytes({(folder / name).read_bytes()!r})")
              for name, folder in SOURCES.items()]
    cells.append(cell("code", dedent(launch).strip()))
    for i, entry in enumerate(cells):
        entry["id"] = f"stop-space-{i}"
    notebook = dict(nbformat=4, nbformat_minor=5, cells=cells,
                    metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python")))
    (HERE / "stopping-rule-space.ipynb").write_text(json.dumps(notebook, indent=1) + "\n")


if __name__ == "__main__":
    build()
