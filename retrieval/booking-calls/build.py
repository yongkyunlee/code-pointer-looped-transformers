"""Rebuild the standalone Kaggle notebook from the committed experiment sources."""
import argparse
import json
import sys
from pathlib import Path
from textwrap import dedent

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "common"))
from build_notebook import SETUP, cell

FILES = ("models.py", "tasks.py", "audit.py", "worker.py", "PREREGISTRATION.md")
LAUNCH = """
import hashlib
import json
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from queue import Queue

cards = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
assert len(cards) == 2 and all("T4" in card for card in cards), cards
out = temp / "agent-tool-depth-evidence"
out.mkdir(exist_ok=True)
slots = Queue()
for gpu in range(2):
    slots.put(gpu)
model_order = ["r4", "ouro14", "r32", "ouro26", "r16", "r8", "regular"]

def run_one(name):
    gpu = slots.get()
    try:
        # Each checkpoint has a private temporary model cache, reclaimed on completion.
        cache = temp / ("agent-weights-" + name)
        options = dict(env, CUDA_VISIBLE_DEVICES=str(gpu), HF_HOME=str(cache),
                       HF_HUB_CACHE=str(cache / "hub"), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        with (out / (name + ".log")).open("w", buffering=1) as log:
            proc = subprocess.Popen([sys.executable, "-u", str(src / "worker.py"), name, str(out)],
                                    cwd=src, env=options, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True)
            for line in proc.stdout:
                log.write(line)
                if any(w in line for w in ("REFERENCE", "MEASURED", "PILOT", "COMPLETE", "Error", "Traceback")):
                    print(name, line.rstrip()[:900], flush=True)
            status = proc.wait()
        if cache.exists():
            shutil.rmtree(cache)
        return name, status
    finally:
        slots.put(gpu)

start = time.monotonic()
with ThreadPoolExecutor(max_workers=2) as pool:
    statuses = dict(pool.map(run_one, model_order))
for label in ("pilot","rows"):
    with (out / (label+".jsonl")).open("wb") as stream:
        for name in model_order:
            part = out / (name+"-"+label+".jsonl")
            if part.exists():
                with part.open("rb") as f:
                    shutil.copyfileobj(f,stream)
status = dict(cards=cards, exit_codes=statuses, seconds=time.monotonic()-start,
              sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in src.iterdir() if p.is_file()})
(out/"run.json").write_text(json.dumps(status,indent=2))
archive_path = work/"agent-tool-depth-results.zip"
with zipfile.ZipFile(archive_path,"w",zipfile.ZIP_DEFLATED,compresslevel=5) as z:
    for p in sorted(out.iterdir()):
        if p.is_file() and not p.name.endswith(("-pilot.jsonl", "-rows.jsonl")):
            z.write(p,p.name)
    for p in sorted(src.iterdir()):
        if p.is_file():
            z.write(p,"source/"+p.name)
print("ARCHIVE",archive_path,archive_path.stat().st_size, status, flush=True)
if any(statuses.values()):
    print("INCOMPLETE: inspect the archived worker logs. The local audit rejects missing workers.", flush=True)
"""


def build(retry_ouro=False):
    cells = [cell("markdown", "# Agent Tool Depth\n\nFrozen checkpoint evaluation on paired courier calls. Select two Tesla T4 GPUs and enable internet. Predictions, reference logits and source hashes are written to the results archive."),
             cell("code", SETUP.strip().replace('out = work / "results"', 'out = temp / "agent-tool-depth-evidence"'))]
    for name in FILES:
        cells.append(cell("code", f"(src / {name!r}).write_bytes({(HERE / name).read_bytes()!r})"))
    launch = dedent(LAUNCH).strip()
    if retry_ouro:
        launch = launch.replace('model_order = ["r4", "ouro14", "r32", "ouro26", "r16", "r8", "regular"]',
                                'model_order = ["ouro14", "ouro26"]')
        cells[0]["source"].append("\n\nRecovery run. Version 2 retained all five Llama workers. This version repeats only the failed Ouro workers. Run build.py without --retry-ouro to regenerate the full seven-checkpoint notebook.")
    cells.append(cell("code", launch))
    for i,c in enumerate(cells):
        c["id"] = f"agent-tools-{i}"
    nb = dict(nbformat=4, nbformat_minor=5, metadata=dict(kernelspec=dict(
        name="python3", display_name="Python 3", language="python")), cells=cells)
    (HERE/"agent-tool-depth.ipynb").write_text(json.dumps(nb,indent=1)+"\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--retry-ouro", action="store_true")
    build(parser.parse_args().retry_ouro)
