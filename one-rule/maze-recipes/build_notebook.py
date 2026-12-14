"""Build the Kaggle notebook from pinned sources, optionally including the large-maze follow-up."""
import argparse
import base64
import io
import json
from pathlib import Path
import re
import subprocess
import zipfile

HERE = Path(__file__).resolve().parent
T1_DIR = "experiments/loop-transformer/maze-recipes"
A_DIR = "experiments/loop-transformer/maze"
A_COMMIT = "7decdbc685f366453c4ad3665472a4d3ae08d4b9"


def make_payload(sources):
    compressed = io.BytesIO()
    with zipfile.ZipFile(compressed, "w") as archive:
        for revision, folder, names in sources:
            if not re.fullmatch("[0-9a-f]{40}", revision):
                raise ValueError("Use the full 40-character Git commit SHA")
            for name in names:
                blob = subprocess.check_output(["git", "show", f"{revision}:{folder}/{name}"], cwd=HERE)
                # ZipInfo defaults to a fixed timestamp so repeating the build
                # with the same Git objects produces the same notebook.
                entry = zipfile.ZipInfo(name)
                archive.writestr(entry, blob, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    return base64.b64encode(compressed.getvalue()).decode("ascii")


def code_cell(identifier, source):
    return dict(cell_type="code", id=identifier, metadata={}, execution_count=None, outputs=[],
                source=source.splitlines(keepends=True))


def unpack_cell(sources):
    payload = make_payload(sources)
    return f"""import base64, io, pathlib, subprocess, sys, zipfile

src = pathlib.Path('/kaggle/temp/maze-recipes/src')
src.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(base64.b64decode('{payload}'))) as archive:
    for name in archive.namelist():
        (src / name).write_bytes(archive.read(name))
"""


def build(source_commit, output, followup_commit=None):
    original = ((source_commit, T1_DIR, ("run.py", "fit_recipe.py", "measure.py", "PREREGISTRATION.md")),
                (A_COMMIT, A_DIR, ("data.py", "train.py", "evaluate.py", "build_demo.py")))
    setup = unpack_cell(original)
    command = f"""subprocess.run([sys.executable, '-u', 'run.py', '--source-commit', '{source_commit}'],
               cwd=src, check=True)"""
    note = (f"# Maze training recipes\n\n"
            f"Run in a private Kaggle notebook with GPU T4 ×2 and Internet enabled. "
            f"Experiment source `{source_commit}`. Experiment A source `{A_COMMIT}`. "
            "The first cell unpacks the code and preregistration. The second runs the experiment.")
    if followup_commit:
        command = "t1_parent_fresh = False\n" + command + "\nt1_parent_fresh = True"
        note += (f" The final cell evaluates the larger mazes using follow-up source `{followup_commit}`. "
                 "It also runs independently with the original results archive in /kaggle/working.")
    cells = [dict(cell_type="markdown", id="maze-recipes", metadata={}, source=note.splitlines(keepends=True)),
             code_cell("unpack", setup), code_cell("run", command)]
    if followup_commit:
        # Reinstall the immutable sources for this cell even in an existing
        # Kaggle session, which may have changed or lost its temporary files.
        followup = (followup_commit, T1_DIR, ("large_followup.py", "LARGE_FOLLOWUP.md"))
        script = unpack_cell((*original, followup)) + f"""
import hashlib
args = [sys.executable, '-u', 'large_followup.py', '--source-commit', '{followup_commit}']
if globals().get('t1_parent_fresh'):
    parent_archive = pathlib.Path('/kaggle/working/maze-recipes-results.zip')
    args.extend(['--expected-parent-sha256', hashlib.sha256(parent_archive.read_bytes()).hexdigest()])
subprocess.run(args, cwd=src, check=True)
"""
        cells.append(code_cell("large-followup", script))
    metadata = dict(kernelspec=dict(name="python3", display_name="Python 3", language="python"),
                    kaggle=dict(accelerator="nvidiaTeslaT4", isGpuEnabled=True, isInternetEnabled=True,
                                language="python", sourceType="notebook", dataSources=[]))
    output.write_text(json.dumps(dict(nbformat=4, nbformat_minor=5, metadata=metadata, cells=cells),
                                 ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--followup-commit", help="Append the standalone, pinned large-board evaluation cell")
    parser.add_argument("--output", type=Path, default=HERE / "maze-recipes.ipynb")
    options = parser.parse_args()
    build(options.source_commit, options.output, options.followup_commit)
