"""Build the standalone Kaggle notebook using W4's verified adapter and setup."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
W4_ADAPTER_SHA = "e94e1da935d2a8de0c089c5849139d66f535468d510b33c1cf34addde3a18b24"
SETUP_MODULE_SHA = "595c483b6e4d70bae557f5b923df9b26275f49ca727acf02c3a3b45d01af49fc"


def verified(path, digest):
    content = path.read_bytes()
    if sha256(content).hexdigest() != digest:
        raise ValueError(f"Source differs from the version used by W4: {path}")
    return content


def build(loop_root):
    verified(loop_root / "build_notebook.py", SETUP_MODULE_SHA)
    sys.path.insert(0, str(loop_root))
    from build_notebook import SETUP, cell

    setup = SETUP.replace('src = temp / "loop-source"',
                          'import tempfile\nif not work.is_dir():\n    raise RuntimeError("Use Kaggle")\n'
                          'temp.mkdir(parents=True, exist_ok=True)\n'
                          'src = Path(tempfile.mkdtemp(prefix="sibling-src-", dir=temp))')
    setup = setup.replace('out = work / "results"', 'out = src').strip()
    sources = {name: (HERE / name).read_bytes()
               for name in ("PREREGISTRATION.md", "prompts.jsonl", "worker.py", "launch.py")}
    sources["mcleish.py"] = verified(loop_root / "trained-depth-sweep" / "mcleish.py", W4_ADAPTER_SHA)
    cells = [cell("markdown", "# Sibling completions\n\nGreedy generation at five depths with two "
                  "released Llama siblings. Select GPU T4 ×2 and turn on Internet in a private notebook. "
                  "The output ZIP contains the exact continuations and token IDs, source files, "
                  "tokenizers, worker logs and reference logit checks."),
             cell("code", setup)]
    for name, content in sources.items():
        cells.append(cell("code", f"(src / {name!r}).write_bytes({content!r})"))
    cells.append(cell("code", 'subprocess.run([sys.executable, "-u", str(src / "launch.py")], '
                      'env=env, check=True)'))
    for i, c in enumerate(cells):
        c["id"] = f"sibling-{i}"
    notebook = dict(nbformat=4, nbformat_minor=5, cells=cells, metadata={
        "kernelspec": {"language": "python", "display_name": "Python 3", "name": "python3"},
        "kaggle": {"isInternetEnabled": True, "isGpuEnabled": True, "language": "python",
                   "sourceType": "notebook"}})
    (HERE / "sibling-completions.ipynb").write_text(json.dumps(notebook, indent=1) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--loop-root", type=Path, default=HERE.parent)
    build(parser.parse_args().loop_root.resolve())
