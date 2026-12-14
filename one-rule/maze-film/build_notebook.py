"""Build a standalone Kaggle notebook from two immutable local Git revisions."""
import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

A_REV = "7decdbc685f366453c4ad3665472a4d3ae08d4b9"
BASE = "experiments/loop-transformer"
HERE = Path(__file__).resolve().parent


def git(*args):
    return subprocess.check_output(["git", *args], cwd=HERE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study_revision", help="Git revision containing the frozen study code and preregistration")
    args = parser.parse_args()
    revision = git("rev-parse", "--verify", args.study_revision + "^{commit}").decode().strip()
    files = {}
    for rev, folder, names in [
        (A_REV, "maze", ("data.py", "train.py")),
        (revision, "maze-film", ("PREREGISTRATION.md", "runner.py", "diagnostics.py")),
    ]:
        for name in names:
            files[name] = git("show", f"{rev}:{BASE}/{folder}/{name}").decode("utf-8")
    payload = json.dumps(files, sort_keys=True).encode()
    packed = base64.b64encode(gzip.compress(payload, mtime=0)).decode()
    digest = hashlib.sha256(payload).hexdigest()
    setup = f"""import base64, gzip, hashlib, json, pathlib, subprocess, sys
src = pathlib.Path('/kaggle/temp/maze-film-source')
src.mkdir(parents=True, exist_ok=True)
payload = gzip.decompress(base64.b64decode('{packed}'))
assert hashlib.sha256(payload).hexdigest() == '{digest}'
for name, source in json.loads(payload).items():
    (src / name).write_bytes(source.encode('utf-8'))
"""
    intro = (
        "# Maze film\n\nSixteen paired seeds, thirteen training checkpoints and a test-depth sweep. "
        "Select GPU T4 ×2 and Internet on. The result archive contains the raw masks, gradient "
        "measurements, weights and sources.\n\n"
        f"Study commit `{revision}`. Experiment A commit `{A_REV}`."
    )
    launch = f"subprocess.run([sys.executable, '-u', 'runner.py', '--source-commit', '{revision}'], cwd=src, check=True)"
    cells = [dict(cell_type="markdown", metadata={}, source=intro.splitlines(True))]
    for source in [setup, launch]:
        cells.append(dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=source.splitlines(True)))
    notebook = dict(nbformat=4, nbformat_minor=4, cells=cells,
                    metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python")))
    (HERE / "maze-film.ipynb").write_text(json.dumps(notebook, indent=1) + "\n")


if __name__ == "__main__":
    main()
