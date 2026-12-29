"""Build the self-contained notebook. All checkpoint execution happens on Kaggle."""
import json
import sys
from pathlib import Path
from textwrap import dedent

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "common"))
from build_notebook import SETUP, cell


def build():
    setup = SETUP.replace('out = work / "results"', 'out = temp / "depth-results"')
    setup += '''
cards = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
assert len(cards) == 2 and all("T4" in c for c in cards), cards
'''
    cells = [cell("markdown", "# Ouro Depth Sweep\n\nShort factual and arithmetic completions across inference depths. "
                  "The output archive includes prompt and generation rows, raw last-token states, worker receipts and executed sources."),
             cell("code", setup.strip())]
    for name in ("adapters.py", "prompts.py", "worker.py", "PREREGISTRATION.md"):
        cells.append(cell("code", f"(src / {name!r}).write_bytes({(HERE / name).read_bytes()!r})"))
    cells.append(cell("code", dedent("""
        from concurrent.futures import ThreadPoolExecutor
        import hashlib
        import json
        import time
        import zipfile

        def run_worker(name, card):
            path = out / f"{name}.log"
            with path.open("w") as log:
                cmd = [sys.executable, "-u", str(src / "worker.py"), name, str(out)]
                p = subprocess.Popen(cmd, cwd=src, env=dict(env, CUDA_VISIBLE_DEVICES=str(card)),
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                for line in p.stdout:
                    log.write(line)
                    log.flush()
                    if any(x in line for x in ("measured", "MEASURED", "Traceback", "Error", "Exception")):
                        print(f"[{name}] {line.rstrip()[:800]}", flush=True)
                status = p.wait()
            if status:
                print(path.read_text()[-4000:], flush=True)
            return status

        started = time.monotonic()
        with ThreadPoolExecutor(max_workers=2) as pool:
            huginn = pool.submit(run_worker, "huginn", 0)
            codes = {name: run_worker(name, 1) for name in ("ouro", "qwen")}
            codes["huginn"] = huginn.result()
        status = dict(exit_codes=codes, seconds=time.monotonic() - started, cards=cards)
        (out / "run.json").write_text(json.dumps(status, indent=2))
        filename = work / "ouro-depth-sweep-results.zip"
        with zipfile.ZipFile(filename, "w", zipfile.ZIP_DEFLATED, compresslevel=5) as archive:
            for p in sorted(out.iterdir()):
                if p.is_file():
                    archive.write(p, p.name)
            for name in ("adapters.py", "worker.py", "prompts.py", "PREREGISTRATION.md"):
                archive.write(src / name, "source/" + name)
        print(status, filename.name, filename.stat().st_size,
              hashlib.sha256(filename.read_bytes()).hexdigest(), flush=True)
        assert not any(codes.values()), codes
    """).strip()))
    for i, c in enumerate(cells):
        c["id"] = f"depth-{i}"
    nb = dict(nbformat=4, nbformat_minor=5, metadata=dict(kernelspec=dict(
        name="python3", display_name="Python 3", language="python")), cells=cells)
    (HERE / "ouro-depth-sweep.ipynb").write_text(json.dumps(nb, indent=1) + "\n")


if __name__ == "__main__":
    build()
