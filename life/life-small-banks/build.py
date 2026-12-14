"""Build the frozen Kaggle notebook from frozen source and the audited K4c archive."""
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
FILES = ("PREREGISTRATION.md", "design.py", "train.py", "figure.py", "worker.py", "audit.py", "launch.py")
K4C = "57670744ba870584f76c27c9a3cc3372c7508d86"
ARCHIVE_SHA = "d623fcb08cb352c6a462bf5b6c3dd2ef377d11331c42fee8aa9926076332a089"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=HERE)


def sources(ref):
    revision = git("rev-parse", "--verify", ref + "^{commit}").decode().strip()
    files = {name: git("show", f"{revision}:{ROOT}life-small-banks/{name}") for name in FILES}
    files["REVISION"] = (revision + "\n").encode()
    data = git("show", f"{K4C}:{ROOT}life-regular-budget/life-regular-budget-results.zip")
    if sha256(data).hexdigest() != ARCHIVE_SHA:
        raise ValueError("Changed K4c evidence ZIP")
    with ZipFile(BytesIO(data)) as archive:
        for name in ("boards.json", "regular_every.pt", "tied_every.pt"):
            files[f"reference/{name}"] = archive.read(f"source/reference/{name}")
        files["reference/k4b-checks.json"] = archive.read("source/reference/k4b-checks.json")
        anchor = {}
        curves = json.loads(archive.read("summary.json"))["curves"]
        for i, seed in enumerate((17, 29, 43, 71)):
            a = {}
            for arm in ("tied_every", "regular_every"):
                log = json.loads(archive.read(f"raw/matched/{seed}-64-{arm}-16384-0.002/train.json"))
                stream = {k: log[k] for k in ("bank_sha256", "index_sha256", "depth_sha256", "board_stream_sha256")}
                if a.setdefault("stream", stream) != stream:
                    raise ValueError("K4c anchor arms used different schedules")
                a[arm] = {g: row["exact_out_of_64_by_seed"][i] for g, row in curves[arm]["64"].items()}
                a[arm]["initial_model_sha256"] = log["initial_model_sha256"]
            anchor[str(seed)] = a
        files["reference/k4c-anchor.json"] = json.dumps(anchor, sort_keys=True).encode()
    return revision, files


def cell(kind, name, source):
    out = dict(cell_type=kind, id=name, metadata={}, source=source.splitlines(keepends=True))
    if kind == "code":
        out.update(outputs=[], execution_count=None)
    return out


def build(ref, local_gate):
    revision, files = sources(ref)
    if local_gate:
        with tempfile.TemporaryDirectory(prefix="small-banks-source-") as tmp:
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
src = Path(tempfile.mkdtemp(prefix='small-banks-source-', dir=temp))
data = base64.b64decode('{b64encode(bundle).decode()}', validate=True)
if hashlib.sha256(data).hexdigest() != '{sha256(bundle).hexdigest()}':
    raise ValueError('Embedded source checksum differs')
with zipfile.ZipFile(io.BytesIO(data)) as z:
    z.extractall(src)"""
    cells = [cell("markdown", "life-small-banks", "# Small training banks for Life\n\n"
                  "Run all cells on two Kaggle T4s. The CPU replay gates precede 40 fresh fits. "
                  f"Frozen source `{revision}`."),
             cell("code", "source", install),
             cell("code", "run", "subprocess.run([sys.executable, '-u', 'launch.py'], cwd=src, check=True)"),
             cell("code", "download", "from IPython.display import FileLink, display\nimport os\n"
                  "os.chdir(work)\ndisplay(FileLink('life-small-banks-results.zip'))")]
    meta = dict(kernelspec=dict(name="python3", display_name="Python 3", language="python"),
                kaggle=dict(accelerator="nvidiaTeslaT4", isGpuEnabled=True, isInternetEnabled=True,
                            language="python", sourceType="notebook"))
    (HERE / "life-small-banks.ipynb").write_text(json.dumps(
        dict(cells=cells, nbformat=4, nbformat_minor=5, metadata=meta), indent=1) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", default="HEAD")
    parser.add_argument("--local-gate", type=Path, metavar="ZIP")
    args = parser.parse_args()
    build(args.ref, args.local_gate)
