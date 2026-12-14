"""Build the frozen Kaggle notebook from K4c code and the audited K4b archive."""
import argparse
from base64 import b64encode
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
ROOT = "experiments/loop-transformer/"
FILES = ("PREREGISTRATION.md", "design.py", "train.py", "dense.py", "worker.py", "audit.py", "launch.py")
K4B = "a9b0e748a0939ede7430543a0f13e0a3a03615ad"
ARCHIVE_SHA = "aa931909daf74c577823473e2f5a57e4162fd8592ac221cd44619af6216b3f43"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=HERE)


def sources(ref):
    revision = git("rev-parse", "--verify", ref + "^{commit}").decode().strip()
    files = {name: git("show", f"{revision}:{ROOT}life-regular-budget/{name}") for name in FILES}
    files["REVISION"] = (revision + "\n").encode()
    data = git("show", f"{K4B}:{ROOT}examples-needed-v2/examples-needed-v2-results.zip")
    if sha256(data).hexdigest() != ARCHIVE_SHA:
        raise ValueError("Changed K4b evidence ZIP")
    with ZipFile(BytesIO(data)) as archive:
        for name in ("boards.json", "regular_every.pt", "tied_every.pt"):
            files[f"reference/{name}"] = archive.read(f"source/reference/{name}")
        files["reference/k4b-checks.json"] = archive.read("raw/data-checks.json")
        files["reference/k4b-curves.json"] = json.dumps(
            json.loads(archive.read("summary.json"))["curves"], sort_keys=True).encode()
    return revision, files


def cell(kind, name, source):
    out = dict(cell_type=kind, id=name, metadata={}, source=source.splitlines(keepends=True))
    if kind == "code":
        out.update(outputs=[], execution_count=None)
    return out


def build(ref, local_gate):
    revision, files = sources(ref)
    if local_gate:
        with tempfile.TemporaryDirectory(prefix="k4c-source-") as tmp:
            for name, content in files.items():
                path = Path(tmp) / name
                path.parent.mkdir(exist_ok=True, parents=True)
                path.write_bytes(content)
            subprocess.run([sys.executable, "-u", "launch.py", "--local-gate", str(local_gate.resolve())],
                           cwd=tmp, check=True)
        return
    buffer = BytesIO()
    with ZipFile(buffer, "w") as z:
        for name, content in sorted(files.items()):
            z.writestr(ZipInfo(name), content, compress_type=ZIP_DEFLATED)
    bundle = buffer.getvalue()
    install = f"""from pathlib import Path
import base64, hashlib, io, subprocess, sys, tempfile, zipfile
work = Path('/kaggle/working')
if not work.is_dir():
    raise RuntimeError('Run on Kaggle with GPU T4 ×2.')
temp = Path('/kaggle/temp')
temp.mkdir(exist_ok=True)
src = Path(tempfile.mkdtemp(prefix='k4c-source-', dir=temp))
data = base64.b64decode('{b64encode(bundle).decode()}', validate=True)
if hashlib.sha256(data).hexdigest() != '{sha256(bundle).hexdigest()}':
    raise ValueError('Embedded source checksum differs')
with zipfile.ZipFile(io.BytesIO(data)) as z:
    z.extractall(src)"""
    cells = [cell("markdown", "k4c", "# Training budget and boards needed to learn Life\n\n"
                  "Use a private notebook with Internet enabled and GPU T4 ×2. Run all cells. "
                  "Replay precedes ten pilot fits. A passing regular pilot starts the 72-fit matched sweep. The ZIP contains the predictions, fit logs, "
                  "checkpoints, summary, figure and replay code. A stopped gate also saves its evidence. "
                  f"Frozen K4c source `{revision}`."),
             cell("code", "source", install),
             cell("code", "run", "subprocess.run([sys.executable, '-u', 'launch.py'], cwd=src, check=True)"),
             cell("code", "download", "from IPython.display import FileLink, display\nimport os\n"
                  "os.chdir(work)\ndisplay(FileLink('life-regular-budget-results.zip'))")]
    meta = dict(kernelspec=dict(name="python3", display_name="Python 3", language="python"),
                kaggle=dict(accelerator="nvidiaTeslaT4", isGpuEnabled=True, isInternetEnabled=True,
                            language="python", sourceType="notebook"))
    (HERE / "life-regular-budget.ipynb").write_text(json.dumps(
        dict(cells=cells, nbformat=4, nbformat_minor=5, metadata=meta), indent=1) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", default="HEAD")
    parser.add_argument("--local-gate", type=Path, metavar="ZIP")
    args = parser.parse_args()
    build(args.ref, args.local_gate)
