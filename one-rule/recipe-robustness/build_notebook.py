"""Build the standalone Kaggle notebook from committed study and Wave 1 sources."""

import argparse
import base64
import hashlib
import io
import json
import re
import subprocess
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


HERE = Path(__file__).resolve().parent
BASE = "experiments/loop-transformer"
MAZE = "7decdbc685f366453c4ad3665472a4d3ae08d4b9"
RECIPES = "d6d99ab1be99b94b541f49009f2f61d6e88266fb"
STUDY_FILES = ("run.py", "worker.py", "carry.py", "carry_model.py", "PREREGISTRATION.md")


def build(revision, output):
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Pass the full SHA of the commit containing the registered study.")
    sources = ((revision, "recipe-robustness", STUDY_FILES),
               (MAZE, "maze", ("data.py", "train.py")),
               (RECIPES, "maze-recipes", ("fit_recipe.py",)))
    index = {}
    packed = io.BytesIO()
    with ZipFile(packed, "w") as archive:
        for commit, folder, names in sources:
            for name in names:
                path = f"{BASE}/{folder}/{name}"
                blob = subprocess.check_output(["git", "show", f"{commit}:{path}"], cwd=HERE)
                index[name] = dict(path=path, commit=commit, sha256=hashlib.sha256(blob).hexdigest())
                archive.writestr(ZipInfo(name), blob, compress_type=ZIP_DEFLATED)
        record = json.dumps(dict(source_commit=revision, sources=index), indent=2, sort_keys=True) + "\n"
        archive.writestr(ZipInfo("source-index.json"), record, compress_type=ZIP_DEFLATED)
    blob = packed.getvalue()
    payload = base64.b64encode(blob).decode("ascii")
    unpack = f"""import base64, hashlib, io, pathlib, subprocess, sys, zipfile

src = pathlib.Path('/kaggle/temp/recipe-robustness/{revision}/src')
if not pathlib.Path('/kaggle/working').is_dir():
    raise RuntimeError('Run this notebook on Kaggle.')
src.mkdir(parents=True, exist_ok=True)
packed = base64.b64decode('{payload}', validate=True)
if hashlib.sha256(packed).hexdigest() != '{hashlib.sha256(blob).hexdigest()}':
    raise RuntimeError('Embedded source checksum mismatch.')
with zipfile.ZipFile(io.BytesIO(packed)) as archive:
    for name in archive.namelist():
        (src / name).write_bytes(archive.read(name))
"""
    launch = f"""subprocess.run([sys.executable, '-u', 'run.py', '--source-commit', '{revision}'],
               cwd=src, check=True)
"""
    intro = (
        "# Training recipes and test-time depth\n\n"
        "Run in one private Kaggle notebook with GPU T4 ×2 and Internet on. "
        "Save & Run All executes the registered seed pairs and writes "
        "`recipe-robustness-results.zip` and its SHA-256 to Output.\n\n"
        f"Study commit `{revision}`. Maze source `{MAZE}`. Recipe source `{RECIPES}`."
    )
    cells = [dict(cell_type="markdown", id="recipe-robustness", metadata={},
                  source=intro.splitlines(keepends=True))]
    for identifier, source in (("unpack", unpack), ("execute", launch)):
        cells.append(dict(cell_type="code", id=identifier, execution_count=None, metadata={},
                          outputs=[], source=source.splitlines(keepends=True)))
    metadata = dict(kernelspec=dict(name="python3", display_name="Python 3", language="python"),
                    kaggle=dict(accelerator="nvidiaTeslaT4", isGpuEnabled=True, isInternetEnabled=True,
                                language="python", sourceType="notebook", dataSources=[]))
    output.write_text(json.dumps(dict(nbformat=4, nbformat_minor=5, metadata=metadata, cells=cells),
                                 indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--output", type=Path, default=HERE / "recipe-robustness.ipynb")
    args = parser.parse_args()
    build(args.source_commit, args.output)
