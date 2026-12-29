"""Build the Kaggle notebook from the registered experiment and the highlighter-scale corpus."""
import base64
import hashlib
import json
from pathlib import Path
import sys
from textwrap import dedent
import zlib

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "common"))
from build_notebook import SETUP, cell

FILES = ("models.py", "readers.py", "worker.py", "PREREGISTRATION.md")

def build():
    corpus = (HERE.parent / "highlighter-scale" / "corpus.jsonl").read_bytes()
    assert hashlib.sha256(corpus).hexdigest() == "3141743c62180152b9604c5691732a6496abed57ff8df766b5e964e7b7e1ce98"
    setup = SETUP.replace('out = work / "results"', 'out = temp / "loop-words-results"')
    setup += '\ncards = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]\n'
    setup += 'assert len(cards) == 2 and all("T4" in name for name in cards), cards\n'
    cells = [cell("markdown", "# Loop Transformer Loop Words\n\nRead recurrent and regular checkpoints on the same held-out passages. The four workers write one archive of token-level predictions and validation receipts."),
             cell("code", setup.strip())]
    payloads = {name: (HERE / name).read_bytes() for name in FILES}
    payloads["corpus.jsonl"] = corpus
    materialize = ["import base64, hashlib, zlib"]
    for name, data in payloads.items():
        payload = base64.b64encode(zlib.compress(data, level=9)).decode("ascii")
        materialize.extend([f"data = zlib.decompress(base64.b64decode({payload!r}))",
                            f"assert hashlib.sha256(data).hexdigest() == {hashlib.sha256(data).hexdigest()!r}",
                            f"(src / {name!r}).write_bytes(data)"])
    cells.append(cell("code", "\n".join(materialize)))
    cells.append(cell("code", dedent("""
        from concurrent.futures import ThreadPoolExecutor
        import json, time, zipfile

        def lane(names, device):
            result = {}
            for name in names:
                log_path = out / (name + ".log")
                worker_env = dict(env, CUDA_VISIBLE_DEVICES=str(device))
                with log_path.open("w", buffering=1) as log:
                    cmd = [sys.executable, "-u", str(src / "worker.py"), name, str(src / "corpus.jsonl"), str(out)]
                    proc = subprocess.Popen(cmd, cwd=src, env=worker_env, stdout=subprocess.PIPE,
                                            stderr=subprocess.STDOUT, text=True)
                    for line in proc.stdout:
                        log.write(line)
                        if any(word in line for word in ("Captured", "Scored", "Error", "Exception", "Traceback")):
                            print(name, line.rstrip()[:650], flush=True)
                    result[name] = proc.wait()
                if result[name]:
                    print(name, log_path.read_text()[-2400:], flush=True)
            return result

        started = time.monotonic()
        with ThreadPoolExecutor(max_workers=2) as pool:
            a = pool.submit(lane, ("retro", "qwen"), 0)
            b = pool.submit(lane, ("ouro", "dense"), 1)
            codes = {**a.result(), **b.result()}
        sources = sorted(p for p in src.iterdir() if p.is_file() and p.name != "corpus.jsonl")
        hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
        run = dict(cards=cards, exit_codes=codes, source_sha256=hashes, seconds=time.monotonic()-started)
        (out / "run.json").write_text(json.dumps(run, indent=2))
        archive = work / "loop-words-results.zip"
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for p in sorted(out.iterdir()):
                if p.is_file() and not p.name.endswith(".partial.gz"):
                    z.write(p, p.name)
            z.write(src / "corpus.jsonl", "corpus.jsonl")
            for p in sources:
                z.write(p, "source/" + p.name)
        print(codes, archive.name, archive.stat().st_size, hashlib.sha256(archive.read_bytes()).hexdigest(), flush=True)
        assert not any(codes.values()), codes
    """).strip()))
    for i, c in enumerate(cells):
        c["id"] = f"loop-words-{i}"
    notebook = dict(nbformat=4, nbformat_minor=5, cells=cells, metadata={
        "kernelspec": dict(name="python3", display_name="Python 3", language="python"),
        "accelerator": "GPU", "kaggle": dict(isInternetEnabled=True, isGpuEnabled=True, accelerator="nvidiaTeslaT4", language="python", sourceType="notebook")})
    (HERE / "loop-words.ipynb").write_text(json.dumps(notebook, indent=1) + "\n")

if __name__ == "__main__":
    build()
