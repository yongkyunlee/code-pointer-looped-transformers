"""Build the private Kaggle notebook from the preregistration and verified sources."""
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys

from prepare import freeze, W4_ARCHIVE_COMMIT, W4_CORPUS_SHA, ZV_PROMPTS_COMMIT, ZV_PROMPTS_SHA


HERE = Path(__file__).resolve().parent
SETUP_MODULE = ("build_notebook.py", "675be438036060693d0af5b18919baa0ff4a40bb",
                "595c483b6e4d70bae557f5b923df9b26275f49ca727acf02c3a3b45d01af49fc")
UPSTREAM = {
    "mcleish.py": ("trained-depth-sweep/mcleish.py", "17e2d9bfe3dbfb8493330cbe9db401e3310270b7",
                   "e94e1da935d2a8de0c089c5849139d66f535468d510b33c1cf34addde3a18b24"),
    "sibling_worker.py": ("sibling-completions/worker.py", "eda4f1d2a0436d0ac3befe1ad5f149691ab57579",
                          "c873a11124bd996ad7a4dc29676a4f238ed50bb555ba573d058400f6743285c1"),
}
LOCAL = ("PREREGISTRATION.md", "design.py", "layer_choice.py", "worker.py", "launch.py")


def verified(path, digest):
    content = path.read_bytes()
    if sha256(content).hexdigest() != digest:
        raise ValueError(f"File differs from the frozen source: {path}")
    return content


def notebook():
    loop_root = HERE.parent
    name, commit, digest = SETUP_MODULE
    setup_path = loop_root.parent / "common" / name
    verified(setup_path, digest)
    # The loader exposes just the shared notebook cell helper and pinned pip environment.
    spec = importlib.util.spec_from_file_location("shared_notebook_setup", setup_path)
    base = importlib.util.module_from_spec(spec)
    sys.dont_write_bytecode = True
    spec.loader.exec_module(base)

    sources = {name: (HERE / name).read_bytes() for name in LOCAL}
    sources.update(freeze(loop_root))
    provenance = {
        "setup_template": {"path": name, "git_commit": commit, "sha256": digest},
        "corpus.jsonl": {"path": "trained-depth-sweep/trained-depth-sweep-results.zip#raw/corpus.jsonl",
                         "git_commit": W4_ARCHIVE_COMMIT, "sha256": W4_CORPUS_SHA},
        "prompts.jsonl": {"path": "sibling-completions/prompts.jsonl", "git_commit": ZV_PROMPTS_COMMIT,
                          "sha256": ZV_PROMPTS_SHA},
    }
    for target, (path, commit, digest) in UPSTREAM.items():
        sources[target] = verified(loop_root / path, digest)
        provenance[target] = {"path": path, "git_commit": commit, "sha256": digest}
    provenance["source_sha256"] = {name: sha256(data).hexdigest() for name, data in sorted(sources.items())}
    sources["provenance.json"] = (json.dumps(provenance, indent=2, sort_keys=True) + "\n").encode()

    setup = base.SETUP.replace('src = temp / "loop-source"', '''import tempfile
if not work.is_dir():
    raise RuntimeError("Use the private Kaggle notebook")
cards = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
if len(cards) != 2 or any("T4" not in card for card in cards):
    raise RuntimeError(f"Select GPU T4 ×2 on Kaggle, got {cards}")
temp.mkdir(parents=True, exist_ok=True)
src = Path(tempfile.mkdtemp(prefix="regular-choice-src-", dir=temp))''')
    setup = setup.replace('lib = temp / "loop-py"',
                          'lib = Path(tempfile.mkdtemp(prefix="regular-choice-py-", dir=temp))')
    setup = setup.replace('out = work / "results"', 'out = src').strip()
    cells = [base.cell("markdown", "# Regular layer choice\n\n"
                       "Run this private notebook with Internet on and GPU T4 ×2. "
                       "Each rule scores the same 320 digit prompts and generates greedy completions "
                       "on the frozen 80-prompt sample and eight plain-language questions. "
                       "The final cell saves the raw results, source, and validation receipts in one ZIP."),
             base.cell("code", setup)]
    for name, content in sources.items():
        cells.append(base.cell("code", f"(src / {name!r}).write_bytes({content!r})"))
    cells.append(base.cell("code", '''import hashlib
import json
provenance = json.loads((src / "provenance.json").read_bytes())
for name, digest in provenance["source_sha256"].items():
    if hashlib.sha256((src / name).read_bytes()).hexdigest() != digest:
        raise ValueError(f"Notebook payload failed verification: {name}")
subprocess.run([sys.executable, "-u", str(src / "launch.py")], env=env, check=True)'''))
    for i, entry in enumerate(cells):
        entry["id"] = f"layer-choice-{i}"
        if entry["cell_type"] == "code":
            compile("".join(entry["source"]), f"cell-{i}", "exec")
    return {
        "nbformat": 4, "nbformat_minor": 5, "cells": cells,
        "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                     "kaggle": {"isInternetEnabled": True, "isGpuEnabled": True, "language": "python",
                                "sourceType": "notebook"}},
    }


if __name__ == "__main__":
    (HERE / "regular-layer-choice.ipynb").write_text(json.dumps(notebook(), indent=1) + "\n")
