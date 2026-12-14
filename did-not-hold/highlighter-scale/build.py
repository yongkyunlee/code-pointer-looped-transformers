"""Build a standalone Kaggle notebook, preserving the exact registered source bytes."""
import base64
import json
from pathlib import Path
import sys
import zlib

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from build_notebook import SETUP, cell

FILES = ("measure.py", "PREREGISTRATION.md", "CORPUS.md", "corpus.jsonl", "build_corpus.py")
LAUNCH = """
import concurrent.futures
import zipfile

assert torch.cuda.device_count() == 2
assert all("T4" in torch.cuda.get_device_name(i) for i in range(2))

def worker(name, card):
    log = out / (name + ".log")
    with log.open("w", buffering=1) as stream:
        proc = subprocess.Popen([sys.executable, "-u", str(src / "measure.py"), name,
                                 str(src / "corpus.jsonl"), str(out)],
                                cwd=src, env=dict(env, CUDA_VISIBLE_DEVICES=str(card)),
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            stream.write(line)
            if line.startswith(name + " "):
                print(line.strip(), flush=True)
        status = proc.wait()
    print(name, status, log.read_text()[-1200:], flush=True)
    if status == 77 and name == "ouro26" and (out / "ouro26.oom.json").exists():
        return
    if status:
        raise RuntimeError(f"{name} failed with status {status}")

def lane(names, card):
    for name in names:
        worker(name, card)

with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    lanes = [pool.submit(lane, ("retro", "ouro26", "qwen"), 0),
             pool.submit(lane, ("ouro", "dense", "huginn"), 1)]
    for job in lanes:
        job.result()

archive = work / "highlighter-scale-results.zip"
with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
    for path in sorted([*out.iterdir(), *src.iterdir()]):
        if path.is_file() and not path.name.endswith(".partial.gz"):
            bundle.write(path, path.name)
print(archive.name, archive.stat().st_size, flush=True)
"""

def build():
    payload = {name: base64.b64encode(zlib.compress((ROOT / name).read_bytes())).decode()
               for name in FILES}
    restore = ("import base64, zlib\nfiles = " + repr(payload) +
               "\nfor name, contents in files.items():\n"
               "    (src / name).write_bytes(zlib.decompress(base64.b64decode(contents)))")
    cells = [cell("markdown", "# Loop Transformer Highlighter Scale\n\n"
                  "Four prespecified passage categories. Six pinned checkpoints. "
                  "The output archive contains the raw token rows, registered protocol and executed measurement source."),
             cell("code", SETUP.strip()), cell("code", restore), cell("code", LAUNCH.strip())]
    for i, item in enumerate(cells):
        item["id"] = f"highlighter-scale-{i}"
    notebook = dict(nbformat=4, nbformat_minor=5, cells=cells,
                    metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python")))
    (ROOT / "highlighter-scale.ipynb").write_text(json.dumps(notebook, indent=1) + "\n")

if __name__ == "__main__":
    build()
