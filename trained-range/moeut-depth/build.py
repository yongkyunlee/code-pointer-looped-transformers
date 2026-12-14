"""Build the private notebook with the same upstream files used by K1."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
K1 = HERE.parent / "moeut-routes"
M5 = HERE.parent / "growth-and-break"
OURO = HERE.parent / "ouro-depth-sweep"


def sources():
    own = ["worker.py", "launch.py", "PREREGISTRATION.md",
           "kernel-metadata.json", "k1-logit-hashes.json"]
    files = {name: (HERE / name).read_bytes() for name in own}
    for name in ["spec.py", "corpus.py", "route_hooks.py", "moeut_loader.py",
                 "data-sha256.json", "prompts.jsonl", "measure.py"]:
        files[name] = (K1 / name).read_bytes()
    files["k1_launch.py"] = (K1 / "launch.py").read_bytes()
    files["growth_measure.py"] = (M5 / "measure.py").read_bytes()
    files["growth-prompts.jsonl"] = (M5 / "prompts.jsonl").read_bytes()
    files["prompts.py"] = (OURO / "prompts.py").read_bytes()
    files["bootstrap.py"] = (K1 / "bootstrap.py").read_bytes().replace(
        b"moeut-routes-results.zip", b"moeut-depth-results.zip")
    return files


def main():
    cells = []

    def add(kind, body):
        cell = dict(id=f"depth-{len(cells)}", cell_type=kind, metadata={}, source=body.splitlines(True))
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    add("markdown", "# MoEUT beyond native depth\n\nPrivate experiment. Select GPU T4 ×2 and enable Internet.")
    add("code", """import os, subprocess, sys, tempfile, time
from pathlib import Path
started = time.time()
temp = Path('/kaggle/temp')
temp.mkdir(exist_ok=True)
src = Path(tempfile.mkdtemp(dir=temp, prefix='moeut-depth-'))
env = dict(os.environ, K1_START=str(started), HF_HUB_DISABLE_XET='1',
           PYTHONHASHSEED='1729', MPLBACKEND='Agg', OMP_NUM_THREADS='2',
           OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
""")
    for name, body in sources().items():
        add("code", f"(src / {name!r}).write_bytes({body!r})")
    add("code", "subprocess.run([sys.executable, '-u', str(src / 'bootstrap.py')], check=True, env=env)")
    notebook = dict(nbformat=4, nbformat_minor=5, cells=cells, metadata={
        "kernelspec": dict(language="python", display_name="Python 3", name="python3"),
        "kaggle": dict(isInternetEnabled=True, isGpuEnabled=True, language="python", sourceType="notebook")})
    (HERE / "moeut-depth.ipynb").write_text(json.dumps(notebook, indent=1) + "\n")


if __name__ == "__main__":
    main()
