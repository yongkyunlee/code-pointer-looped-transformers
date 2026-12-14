"""Write a single self-contained Kaggle cell (cell.py) for an experiment directory.

Usage: python build_cell.py DIR [--deps] [--launch-args "ARGS"] [--name cell.py]
"""
import argparse
from base64 import b64encode
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_LZMA, ZipFile, ZipInfo

DEPS = ["transformers==4.55.0", "tokenizers==0.21.4", "huggingface-hub==0.36.0", "accelerate==1.10.1"]


def build(folder, deps, launch_args="", name="cell.py"):
    folder = Path(folder).resolve()
    buf = BytesIO()
    names = []
    with ZipFile(buf, "w") as z:
        for f in sorted(folder.iterdir()):
            if f.is_file() and f.suffix in (".py", ".json") and not f.name.startswith(("cell", "results")) and f.name not in ("build_cell.py", "analyze.py"):
                z.writestr(ZipInfo(f.name), f.read_bytes(), compress_type=ZIP_LZMA)
                names.append(f.name)
    data = buf.getvalue()
    extra = "".join(f", {a!r}" for a in launch_args.split())
    pip = ""
    if deps:
        pip = f"""lib = temp / 'loop-py'
lib.mkdir(exist_ok=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--disable-pip-version-check', '--no-deps',
                '--target', str(lib), *{DEPS!r}], check=True)
env.update(PYTHONPATH=str(lib) + os.pathsep + env.get('PYTHONPATH', ''), HF_HOME=str(temp / 'hf'),
           HF_HUB_CACHE=str(temp / 'hf' / 'hub'), HF_HUB_DISABLE_XET='1')
"""
    cell = f"""# {folder.name}: files {', '.join(names)}
import base64, hashlib, io, os, subprocess, sys, tempfile, zipfile
from pathlib import Path
temp = Path('/kaggle/temp'); temp.mkdir(exist_ok=True)
src = Path(tempfile.mkdtemp(prefix='{folder.name}-', dir=temp))
data = base64.b64decode('{b64encode(data).decode()}')
assert hashlib.sha256(data).hexdigest() == '{sha256(data).hexdigest()}', 'source checksum differs'
zipfile.ZipFile(io.BytesIO(data)).extractall(src)
env = dict(os.environ, PYTHONUNBUFFERED='1', MPLBACKEND='Agg')
{pip}subprocess.run([sys.executable, '-u', 'launch.py'{extra}], cwd=src, env=env, check=True)
"""
    (folder / name).write_text(cell)
    print(folder.name, len(cell), "chars", sha256(data).hexdigest())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--deps", action="store_true")
    ap.add_argument("--launch-args", default="")
    ap.add_argument("--name", default="cell.py")
    a = ap.parse_args()
    build(a.folder, a.deps, a.launch_args, a.name)
