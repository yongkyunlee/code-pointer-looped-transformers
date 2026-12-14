"""Pack the maze experiment into a standalone Kaggle notebook."""
import base64
import gzip
import json
from pathlib import Path

here = Path(__file__).resolve().parent
names = ("data.py", "train.py", "evaluate.py", "run.py", "build_demo.py")
source = {name: (here / name).read_text() for name in names}
payload = base64.b64encode(gzip.compress(json.dumps(source).encode(), mtime=0)).decode()
setup = f"""import base64, gzip, json, pathlib, subprocess, sys
src = pathlib.Path('/kaggle/temp/maze-experiment')
src.mkdir(parents=True, exist_ok=True)
for name, text in json.loads(gzip.decompress(base64.b64decode('{payload}'))).items():
    (src / name).write_text(text)
"""
cells = [dict(cell_type="markdown", metadata={}, source=["# Loop Transformer maze extrapolation\n",
         "Paired 9×9 maze training and held-out evaluation. Select GPU T4 ×2, then run all cells."]),
         *[dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=s.splitlines(True))
           for s in [setup, "subprocess.run([sys.executable, '-u', 'run.py'], cwd=src, check=True)"]]]
nb = dict(nbformat=4, nbformat_minor=4, cells=cells,
          metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python")))
(here / "maze-extrapolation.ipynb").write_text(json.dumps(nb, indent=1) + "\n")
