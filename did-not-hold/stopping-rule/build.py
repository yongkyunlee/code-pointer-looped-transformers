"""Build a self-contained private Kaggle notebook. This script performs no inference."""
import json
import sys
from pathlib import Path
from textwrap import dedent

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from build_notebook import SETUP, cell

FILES = ("worker.py", "build_corpus.py", "corpus.jsonl", "PREREGISTRATION.md", "build.py")
LAUNCH = """
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import queue
import time
import zipfile

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

cards = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
assert len(cards) == 2 and all("T4" in card for card in cards), cards
slots = queue.Queue()
for card in range(2):
    slots.put(card)

def measure(name):
    card = slots.get()
    try:
        logpath = out / f"{name}.log"
        with logpath.open("w", buffering=1) as logfile:
            command = [sys.executable, "-u", str(src / "worker.py"), name,
                       str(src / "corpus.jsonl"), str(out)]
            p = subprocess.Popen(command, cwd=src, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True,
                                 env=dict(env, CUDA_VISIBLE_DEVICES=str(card)))
            for line in p.stdout:
                logfile.write(line)
                if any(word in line for word in ("validated", "measured", "Error", "Exception")):
                    print(f"[{name}] {line.rstrip()[:800]}", flush=True)
            status = p.wait()
        if status:
            print(logpath.read_text()[-3500:], flush=True)
        return status
    finally:
        slots.put(card)

started = time.monotonic()
names = ("huginn", "retro8", "ouro", "retro4", "dense")
with ThreadPoolExecutor(max_workers=2) as pool:
    codes = dict(zip(names, pool.map(measure, names)))
sources = {p.name: digest(p) for p in sorted(src.iterdir()) if p.is_file()}
receipt = dict(exit_codes=codes, cards=cards, seconds=time.monotonic()-started, sources=sources)
(out / "run.json").write_text(json.dumps(receipt, indent=2))
archive = work / "stopping-rule-results.zip"
with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(out.iterdir()):
        if p.is_file():
            z.write(p, p.name)
    for name in sources:
        z.write(src / name, "source/" + name)
print("Result", archive.name, archive.stat().st_size, digest(archive), receipt, flush=True)
assert all(code == 0 for code in codes.values()), codes
"""


def build():
    setup = SETUP.replace('src = temp / "loop-source"',
                          'import tempfile\ntemp.mkdir(parents=True, exist_ok=True)\nsession = Path(tempfile.mkdtemp(dir=temp))\nsrc = session / "src"')
    setup = setup.replace('out = work / "results"', 'out = session / "results"')
    cells = [cell("markdown", "# Loop Transformer Stopping Rule\n\nOne private run on two T4s. "
                  "Score the digits 0 through 9 on paired addition and lookup prompts. "
                  "Save every candidate exit and the native validation receipts."),
             cell("code", dedent(setup).strip())]
    for name in FILES:
        cells.append(cell("code", f"(src / {name!r}).write_bytes({(HERE / name).read_bytes()!r})"))
    cells.append(cell("code", dedent(LAUNCH).strip()))
    for i, entry in enumerate(cells):
        entry["id"] = f"stop-{i}"
    notebook = dict(nbformat=4, nbformat_minor=5, cells=cells,
                    metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python")))
    (HERE / "stopping-rule.ipynb").write_text(json.dumps(notebook, indent=1) + "\n")


if __name__ == "__main__":
    build()
