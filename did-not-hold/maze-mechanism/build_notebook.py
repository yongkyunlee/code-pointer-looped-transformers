"""Bundle pinned model code and protocol into an importable Kaggle notebook."""
from pathlib import Path
import base64
import gzip
import json

HERE = Path(__file__).resolve().parent
source = {p.name:p.read_text() for p in [HERE.parent / "maze" / n for n in ("data.py","train.py")]}
for name in ("run.py","probes.py","cone_stop.py","PREREGISTRATION.md","probes_protocol.md","cone_protocol.md"):
    source[name] = (HERE / name).read_text()

def cell(content, kind="code"):
    base = dict(cell_type=kind, metadata={}, source=content.splitlines(True))
    if kind == "code":
        base.update(execution_count=None, outputs=[])
    return base

payload = base64.b64encode(gzip.compress(json.dumps(source).encode(),mtime=0)).decode()
cells = [
    cell("# Maze mechanism\nFrozen Experiment A checkpoints. Select T4 ×2 and attach the checkpoint notebook output. For another recipe, select its zip, enter its source revision and choose its two recipe names. Clear the original hash or replace it with the new archive’s digest.\n", "markdown"),
    cell("""from pathlib import Path
# Set to an attached archive's absolute path to override discovery.
CHECKPOINT_ZIP = None
EXPECTED_SHA256 = "04b974b19cf7bec718e9e3461be89dea954f61598d730b0a6811a93ec8b618e3"
SOURCE_COMMIT = ""  # Alternate archives may carry their own source_commit.
TIED_RECIPE = "tied"  # e.g. random_all
REGULAR_RECIPE = "untied"  # e.g. regular8
"""),
    cell(f"""import base64, gzip, json, subprocess, sys
src = Path('/kaggle/temp/maze-mechanism')
src.mkdir(parents=True, exist_ok=True)
for name, body in json.loads(gzip.decompress(base64.b64decode('{payload}'))).items():
    (src / name).write_text(body)
"""),
    cell("""if CHECKPOINT_ZIP:
    checkpoint = Path(CHECKPOINT_ZIP)
else:
    matches = list(Path("/kaggle/input").rglob("maze-results.zip"))
    if len(matches) != 1:
        raise ValueError(f"Set CHECKPOINT_ZIP to one attached archive. Found {matches}")
    checkpoint = matches[0]
subprocess.run([sys.executable, "-u", "run.py", "--zip", str(checkpoint),
                "--tied", TIED_RECIPE, "--regular", REGULAR_RECIPE,
                "--commit", SOURCE_COMMIT, "--sha256", EXPECTED_SHA256], cwd=src, check=True)
""")]
nb = dict(nbformat=4,nbformat_minor=4,cells=cells,metadata=dict(kernelspec=dict(
    name="python3",display_name="Python 3",language="python")))
(HERE / "maze-mechanism.ipynb").write_text(json.dumps(nb,indent=1) + "\n")
