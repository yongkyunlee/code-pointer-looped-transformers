"""Build the private Kaggle notebook from immutable experiment and W1 sources."""

import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from control_data import T4_SOURCE, verify_controls


HERE = Path(__file__).resolve().parent
BASE = "experiments/loop-transformer"
W1 = "752bdcd26d75106b7a825517a8145837b3520f91"
MAZE = "7decdbc685f366453c4ad3665472a4d3ae08d4b9"
RECIPES = "d6d99ab1be99b94b541f49009f2f61d6e88266fb"


def source_bundle(revision):
    entries = [
        (revision, "repeat-control", name, name)
        for name in ("run.py", "worker.py", "control_data.py", "PREREGISTRATION.md")
    ]
    entries.extend([
        (T4_SOURCE, "tying-dial", "worker.py", "t4_worker.py"),
        (W1, "recipe-robustness", "worker.py", "w1_worker.py"),
        (W1, "recipe-robustness", "run.py", "w1_run.py"),
        (W1, "recipe-robustness", "carry.py", "carry.py"),
        (W1, "recipe-robustness", "carry_model.py", "carry_model.py"),
        (MAZE, "maze", "data.py", "data.py"),
        (MAZE, "maze", "train.py", "train.py"),
        (RECIPES, "maze-recipes", "fit_recipe.py", "fit_recipe.py"),
    ])
    index = {}
    packed = io.BytesIO()
    with ZipFile(packed, "w") as z:
        for commit, directory, name, alias in entries:
            path = f"{BASE}/{directory}/{name}"
            data = subprocess.check_output(["git", "show", f"{commit}:{path}"], cwd=HERE)
            index[alias] = dict(path=path, commit=commit, sha256=hashlib.sha256(data).hexdigest())
            z.writestr(ZipInfo(alias), data, compress_type=ZIP_DEFLATED)
        data = json.dumps(dict(source_commit=revision, sources=index), indent=2, sort_keys=True) + "\n"
        z.writestr(ZipInfo("source-index.json"), data, compress_type=ZIP_DEFLATED)
    return packed.getvalue()


def cell(kind, identifier, text):
    data = dict(cell_type=kind, id=identifier, metadata={}, source=text.splitlines(keepends=True))
    if kind == "code":
        data.update(execution_count=None, outputs=[])
    return data


def build(revision, output):
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Use the full SHA of the frozen training source.")
    receipt = verify_controls(HERE.parent / "tying-dial/tying-dial-results.zip", repo=HERE)
    print(f"Verified {len(receipt['checkpoints'])} control checkpoints against the original archive and Git.")
    packed = source_bundle(revision)
    encoded = base64.b64encode(packed).decode("ascii")
    intro = f"""# Middle-pair repetition at extra depth

Run on GPU T4 ×2 with Internet enabled in a private notebook. Attach the output of the private notebook `yongkyunlee/tying-dial`, version 3, containing `tying-dial-results.zip`. The run verifies every original endpoint, trains sixteen new models, and evaluates the four registered schedules.

Frozen source `{revision}`. The final cell links the evidence archive and its checksum.
"""
    unpack = f"""import base64, hashlib, io, pathlib, subprocess, sys, zipfile

work = pathlib.Path('/kaggle/working')
if not work.is_dir():
    raise RuntimeError('Run in the private Kaggle notebook.')
src = pathlib.Path('/kaggle/temp/repeat-control/{revision}/src')
src.mkdir(parents=True, exist_ok=True)
packed = base64.b64decode('{encoded}', validate=True)
if hashlib.sha256(packed).hexdigest() != '{hashlib.sha256(packed).hexdigest()}':
    raise ValueError('Frozen source checksum mismatch.')
with zipfile.ZipFile(io.BytesIO(packed)) as archive:
    for filename in archive.namelist():
        (src / filename).write_bytes(archive.read(filename))
"""
    launch = f"""subprocess.run([sys.executable, '-u', 'run.py', '--source-commit', '{revision}'],
               cwd=src, check=True)
"""
    links = """from IPython.display import FileLink, display
import os

os.chdir(work)
print((work / 'repeat-control-results.zip.sha256').read_text())
display(FileLink('repeat-control-results.zip'))
display(FileLink('repeat-control-results.zip.sha256'))
"""
    cells = [cell("markdown", "protocol", intro), cell("code", "source", unpack),
             cell("code", "experiment", launch), cell("code", "output", links)]
    meta = dict(kernelspec=dict(name="python3", display_name="Python 3", language="python"),
                kaggle=dict(accelerator="nvidiaTeslaT4", isGpuEnabled=True, isInternetEnabled=True,
                            language="python", sourceType="notebook", dataSources=[]))
    output.write_text(json.dumps(dict(nbformat=4, nbformat_minor=5, metadata=meta, cells=cells),
                                 indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--output", type=Path, default=HERE / "repeat-control.ipynb")
    args = parser.parse_args()
    build(args.source_commit, args.output)
