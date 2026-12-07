"""Build a self-contained Kaggle notebook using the Wave 1 dependency setup."""
import base64
import json
from pathlib import Path
import sys
import zlib

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent.parent / "common"))
from build_notebook import SETUP, cell

SOURCES = ("corpus.jsonl", "build_corpus.py", "measure.py", "PREREGISTRATION.md")
LAUNCH = """
import concurrent.futures
import hashlib
import zipfile

assert torch.cuda.device_count() == 2
assert all("T4" in torch.cuda.get_device_name(i) for i in range(2))
def lane(names, card):
    for name in names:
        log = out / (name + ".log")
        with log.open("w", buffering=1) as target:
            p = subprocess.Popen([sys.executable, "-u", str(src / "measure.py"), name,
                                  str(src / "corpus.jsonl"), str(out)], cwd=src,
                                 env=dict(env, CUDA_VISIBLE_DEVICES=str(card)),
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in p.stdout:
                target.write(line)
                if line.startswith(name + " "):
                    print(line.rstrip(), flush=True)
            status = p.wait()
        if status:
            raise RuntimeError(f"{name} failed: {log.read_text()[-3000:]}")

with concurrent.futures.ThreadPoolExecutor(2) as pool:
    jobs = [pool.submit(lane, names, card) for card, names in
            enumerate([("ouro26", "dense"), ("retro", "ouro")])]
    for job in concurrent.futures.as_completed(jobs):
        job.result()

archive = work / "highlighter-answers-results.zip"
with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
    for path in sorted([*src.iterdir(), *out.iterdir()]):
        if path.is_file():
            bundle.write(path, path.name)
print("COMPLETE", archive.stat().st_size, hashlib.sha256(archive.read_bytes()).hexdigest())
"""

def build():
    packed = {f: base64.b64encode(zlib.compress((ROOT / f).read_bytes())).decode() for f in SOURCES}
    restore = ("import base64, zlib\nfiles = " + repr(packed) +
               "\nfor name, blob in files.items():\n"
               "    (src / name).write_bytes(zlib.decompress(base64.b64decode(blob)))")
    cells = [cell("markdown", "# Highlighter answers\n\nFour pinned checkpoints answer 192 questions at fixed depths. The archive contains the registered protocol, the raw generations and FP16 controls."),
             cell("code", SETUP.strip()), cell("code", restore), cell("code", LAUNCH.strip())]
    for index, item in enumerate(cells):
        item["id"] = f"highlighter-answers-{index}"
    nb = dict(nbformat=4, nbformat_minor=5, cells=cells,
              metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python")))
    (ROOT / "highlighter-answers.ipynb").write_text(json.dumps(nb, indent=1) + "\n")

if __name__ == "__main__":
    build()
