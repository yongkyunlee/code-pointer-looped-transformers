"""Build the private Kaggle notebook from the registered Git objects."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
EXPERIMENTS = "experiments/loop-transformer"
ARCHIVE_REV = "1f9c7d507246bf8fec5a239eb03bc19e3700b270"
TRAIN_REV = "24a3843f379f525211beb8c75cfe9a063277cae2"
ARCHIVE_HASH = "6dd480ee3346dfdef040678db0e570639b837e12de01ad9a3e97b7e587ff3d50"


def blob(revision, path):
    return subprocess.check_output(["git", "show", f"{revision}:{EXPERIMENTS}/{path}"], cwd=HERE)


def cell(name, source, markdown=False):
    result = dict(id=name, metadata={}, cell_type="markdown" if markdown else "code",
                  source=source.splitlines(keepends=True))
    if not markdown:
        result.update(execution_count=None, outputs=[])
    return result


def build(revision, output):
    revision = subprocess.check_output(["git", "rev-parse", "--verify", revision + "^{commit}"],
                                       cwd=HERE, text=True).strip()
    raw = blob(ARCHIVE_REV, "life-loop/life-loop-results.zip")
    if hashlib.sha256(raw).hexdigest() != ARCHIVE_HASH:
        raise ValueError("The checkpoint archive differs from its registered digest")
    intro = ("# Life Fair\n\nPrivate Kaggle CPU notebook. Use Internet on. "
             "Twelve archived checkpoints predict 32 generations with FP32 arithmetic. "
             f"The experiment source is pinned to `{revision}`. "
             "Attach the output of yongkyunlee/loop-transformer-life-loop, version 1, as notebook input. The final cell writes the raw prediction archive to the Output tab.\n")
    setup = """import base64, hashlib, pathlib, subprocess, sys
root = pathlib.Path('/kaggle/temp/life-fair')
if not pathlib.Path('/kaggle/working').is_dir():
    raise RuntimeError('Use the private Kaggle notebook')
root.mkdir(parents=True, exist_ok=True)
"""
    cells = [cell("overview", intro, markdown=True), cell("setup", setup)]
    # The attached private Kaggle output is the exact ZIP tracked by Git.
    mount_cell = """import shutil
archives = list(pathlib.Path('/kaggle/input').rglob('life-loop-results.zip'))
verified = [path for path in archives if hashlib.sha256(path.read_bytes()).hexdigest() == 'ARCHIVE_HASH']
if len(verified) != 1:
    raise ValueError('Attach the original Loop Transformer Life Loop output (version 1)')
shutil.copyfile(verified[0], root / 'life-loop-results.zip')
print('Mounted archive verified:', verified[0])
""".replace('ARCHIVE_HASH', ARCHIVE_HASH)
    cells.append(cell("archived-checkpoints", mount_cell))
    for src_rev, folder, name in ((TRAIN_REV, "life-loop", "train.py"),
                                  (TRAIN_REV, "life-loop", "measure.py"),
                                  (revision, "life-fair", "evaluate.py"),
                                  (revision, "life-fair", "PREREGISTRATION.md")):
        content = blob(src_rev, f"{folder}/{name}")
        encoded = base64.b64encode(content).decode("ascii")
        cells.append(cell(name.split(".")[0].lower(), f"(root / '{name}').write_bytes(base64.b64decode('{encoded}'))\n"))
    cells.append(cell("run-evaluation", f"subprocess.run([sys.executable, '-u', 'evaluate.py', '--source-commit', "
                      f"'{revision}'], cwd=root, check=True)\n"))
    metadata = dict(kernelspec=dict(name="python3", display_name="Python 3", language="python"),
                    kaggle=dict(isInternetEnabled=True, isGpuEnabled=False, language="python",
                                sourceType="notebook", dataSources=[]))
    output.write_text(json.dumps(dict(nbformat=4, nbformat_minor=5, metadata=metadata, cells=cells),
                                 ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("revision")
    parser.add_argument("--output", type=Path, default=HERE / "life-fair.ipynb")
    args = parser.parse_args()
    build(args.revision, args.output)
