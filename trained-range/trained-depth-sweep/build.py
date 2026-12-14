"""Pack the pinned environment and exact experiment sources into one uploadable notebook."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from build_notebook import SETUP, cell

FILES = ("PREREGISTRATION.md", "corpus.py", "mcleish.py", "contrasts.py", "worker.py", "launch.py")
SETUP_CELL = SETUP.replace('src = temp / "loop-source"', 'src = temp / "trained-depth-source"').replace(
    'out = work / "results"', 'out = src').strip()
cells = [cell("markdown", "# Trained Depth Sweep\n\nFour recurrent Llama checkpoints and their regular sibling "
              "answer the same 320 digit questions at increasing depth. Ouro and Huginn supply external comparisons."),
         cell("code", SETUP_CELL)]
for name in FILES:
    cells.append(cell("code", f"(src / {name!r}).write_bytes({(HERE / name).read_bytes()!r})"))
cells.append(cell("code", 'subprocess.run([sys.executable, "-u", str(src / "launch.py")], env=env, check=True)'))
for i, item in enumerate(cells):
    item["id"] = f"trained-depth-{i}"
nb = dict(nbformat=4, nbformat_minor=5, cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
(HERE / "trained-depth-sweep.ipynb").write_text(json.dumps(nb, indent=1) + "\n")
