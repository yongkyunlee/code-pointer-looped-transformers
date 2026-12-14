"""Package immutable Git blobs in the private Kaggle notebook."""

import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


HERE = Path(__file__).resolve().parent
BASE = "experiments/loop-transformer"
MAZE = "7decdbc685f366453c4ad3665472a4d3ae08d4b9"
RECIPES = "d6d99ab1be99b94b541f49009f2f61d6e88266fb"
W1 = "752bdcd26d75106b7a825517a8145837b3520f91"


def payload(revision):
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Pass the full commit SHA that contains the protocol and training code.")
    sources = (
        (revision, "tying-dial", ("run.py", "worker.py", "PREREGISTRATION.md")),
        (W1, "recipe-robustness", ("run.py", "worker.py", "carry.py", "carry_model.py")),
        (MAZE, "maze", ("data.py", "train.py")),
        (RECIPES, "maze-recipes", ("fit_recipe.py",)),
    )
    index = {}
    packed = io.BytesIO()
    with ZipFile(packed, "w") as archive:
        for commit, folder, names in sources:
            for name in names:
                path = f"{BASE}/{folder}/{name}"
                blob = subprocess.check_output(["git", "show", f"{commit}:{path}"], cwd=HERE)
                alias = f"w1_{name}" if folder == "recipe-robustness" and name in ("run.py", "worker.py") else name
                index[alias] = dict(path=path, commit=commit, sha256=hashlib.sha256(blob).hexdigest())
                archive.writestr(ZipInfo(alias), blob, compress_type=ZIP_DEFLATED)
        index_blob = json.dumps(dict(source_commit=revision, sources=index), indent=2, sort_keys=True) + "\n"
        archive.writestr(ZipInfo("source-index.json"), index_blob, compress_type=ZIP_DEFLATED)
    return packed.getvalue()


def cell(kind, identifier, source):
    item = dict(cell_type=kind, id=identifier, metadata={}, source=source.splitlines(keepends=True))
    if kind == "code":
        item.update(execution_count=None, outputs=[])
    return item


def build(revision, output, diagnostic_commit=None):
    packed = payload(revision)
    encoded = base64.b64encode(packed).decode("ascii")
    intro = f"""# Weight sharing in an eight-block Transformer

Run this private notebook with **GPU T4 ×2** and **Internet on**. It trains the registered maze and addition models for eight paired seeds. Download the results archive and its SHA-256 from Output after execution.

Registered study commit `{revision}`. W1 training commit `{W1}`.

After an interruption, rerun the cells in the same session. Completed fits are also stored under `/kaggle/working/tying-dial-resume/{revision}`. If a previous version preserved partial Output, attaching that version's output as an input to this notebook lets a fresh session resume after verifying the saved fits.
"""
    unpack = f"""import base64, hashlib, io, pathlib, subprocess, sys, zipfile

working = pathlib.Path('/kaggle/working')
if not working.is_dir():
    raise RuntimeError('Run on Kaggle.')
src = pathlib.Path('/kaggle/temp/tying-dial/{revision}/src')
src.mkdir(parents=True, exist_ok=True)
packed = base64.b64decode('{encoded}', validate=True)
if hashlib.sha256(packed).hexdigest() != '{hashlib.sha256(packed).hexdigest()}':
    raise RuntimeError('Embedded source checksum mismatch.')
with zipfile.ZipFile(io.BytesIO(packed)) as archive:
    for name in archive.namelist():
        (src / name).write_bytes(archive.read(name))
"""
    launch = f"""subprocess.run([sys.executable, '-u', 'run.py', '--source-commit', '{revision}'],
               cwd=src, check=True)
"""
    links = """from IPython.display import FileLink, display
import os

os.chdir(working)
for archive in sorted(working.glob('tying-dial-results*.zip')):
    display(FileLink(archive.name))
    display(FileLink(archive.name + '.sha256'))
"""
    cells = [cell("markdown", "tying-dial", intro), cell("code", "unpack", unpack),
             cell("code", "train", launch), cell("code", "download", links)]
    if diagnostic_commit:
        if not re.fullmatch(r"[0-9a-f]{40}", diagnostic_commit):
            raise ValueError("Use the full Git SHA of the diagnostic.")
        name = "precision_diagnostic.py"
        script = subprocess.check_output(["git", "show", f"{diagnostic_commit}:{BASE}/tying-dial/{name}"], cwd=HERE)
        original_zip = "94dcbbdf18d6408d476c7f7a842037afaa5bf7789df7a7716eff38777afad49e"
        guard = f"""# A saved original run can be audited in the same session without retraining.
study_archive = working / 'tying-dial-results.zip'
if study_archive.is_file() and hashlib.file_digest(study_archive.open('rb'), 'sha256').hexdigest() == '{original_zip}':
    print('The original training archive is already present and its SHA-256 matches.')
else:
"""
        cells[2] = cell("code", "train", guard + "".join("    " + line for line in launch.splitlines(True)))
        followup = f"""# Post hoc precision check on the original seed-1733 checkpoint.
from IPython.display import FileLink, display
run_root = src.parent / 'evidence' / 'fits' / 'maze' / '1733' / 'l3'
original_hash = '3565b189b918d8121b0b070a4635b4c393381efe47088900e7d8eaaf916004cc'
if not (run_root / 'checkpoint.pt').exists():
    # Restore this fit from the full study archive in a fresh session.
    run_root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(study_archive) as archive:
        for filename in ('checkpoint.pt', 'fit.json', 'ref.npz'):
            (run_root / filename).write_bytes(archive.read('fits/maze/1733/l3/' + filename))
if hashlib.sha256((run_root / 'checkpoint.pt').read_bytes()).hexdigest() == original_hash:
    followup_src = src / 'precision_diagnostic.py'
    diagnostic = base64.b64decode('{base64.b64encode(script).decode("ascii")}', validate=True)
    assert hashlib.sha256(diagnostic).hexdigest() == '{hashlib.sha256(script).hexdigest()}'
    followup_src.write_bytes(diagnostic)
    subprocess.run([sys.executable, '-u', str(followup_src), 'run', '--diagnostic-commit',
                    '{diagnostic_commit}'], cwd=src, check=True)
    display(FileLink('tying-dial-precision.zip'))
else:
    print('The post hoc check applies to the original archived checkpoint.')
"""
        cells.extend([cell("markdown", "precision-note", "## Post hoc precision check\n\n"
                           "One maze checkpoint exceeded the registered FP16 logit tolerance at 32 calls. "
                           "This cell compares the stored checkpoint in FP16 and FP32 on all 128 transfer boards. "
                           "The original FP16 results remain in the study archive.\n"),
                      cell("code", "precision-check", followup)])
    metadata = dict(kernelspec=dict(name="python3", display_name="Python 3", language="python"),
                    kaggle=dict(accelerator="nvidiaTeslaT4", isGpuEnabled=True, isInternetEnabled=True,
                                language="python", sourceType="notebook", dataSources=[]))
    notebook = dict(nbformat=4, nbformat_minor=5, metadata=metadata, cells=cells)
    output.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--output", type=Path, default=HERE / "tying-dial.ipynb")
    parser.add_argument("--diagnostic-commit", help="Append the post hoc check for the original archive.")
    args = parser.parse_args()
    build(args.source_commit, args.output, args.diagnostic_commit)
