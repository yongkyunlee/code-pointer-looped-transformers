"""Embed the committed experiment with the existing maze notebook packer."""
import argparse
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
PACKER = runpy.run_path(str(HERE.parent / "maze-recipes" / "build_notebook.py"))
FILES = ("train.py", "measure.py", "run.py", "PREREGISTRATION.md")


def build(revision, destination):
    packed = PACKER["make_payload"](((revision, "experiments/loop-transformer/life-loop", FILES),))
    setup = f"""import base64, io, pathlib, subprocess, sys, zipfile
src = pathlib.Path('/kaggle/temp/life-loop-src')
src.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(base64.b64decode('{packed}'))) as bundle:
    for name in bundle.namelist():
        (src / name).write_bytes(bundle.read(name))
"""
    launch = f"""subprocess.run([sys.executable, '-u', 'run.py', '--source-commit', '{revision}'],
               cwd=src, check=True)
"""
    note = (f"# Game of Life inside a Transformer\n\nPrivate Kaggle experiment with two T4s and Internet enabled. "
            f"The source and preregistration are pinned to `{revision}`. "
            "The output archive contains checkpoint weights, packed predictions and numerical checks.")
    code = PACKER["code_cell"]
    cells = [dict(cell_type="markdown", id="life-loop", metadata={}, source=note.splitlines(keepends=True)),
             code("sources", setup), code("train-and-measure", launch)]
    metadata = dict(kernelspec=dict(name="python3", display_name="Python 3", language="python"),
                    kaggle=dict(accelerator="nvidiaTeslaT4", isGpuEnabled=True, isInternetEnabled=True,
                                language="python", sourceType="notebook", dataSources=[]))
    notebook = dict(nbformat=4, nbformat_minor=5, metadata=metadata, cells=cells)
    destination.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_commit")
    parser.add_argument("--output", type=Path, default=HERE / "life-loop.ipynb")
    args = parser.parse_args()
    build(args.source_commit, args.output)

