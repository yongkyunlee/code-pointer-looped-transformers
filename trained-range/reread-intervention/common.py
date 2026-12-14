"""Frozen inputs and paths shared by workers and offline audit."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
GROWTH = ROOT.parent / "growth-and-break"
SWAP = ROOT.parent / "question-swap"
DEPTH = ROOT.parent / "ouro-depth-sweep"
RAW = ROOT / "raw"
PROTOCOL = "d2c3424187f41bf2fa49fbcce4d9d984932a9d70"
PINS = json.loads((GROWTH / "models.json").read_text())
ALPHAS = {"ouro-0": 0, "ouro-0.05": .05, "ouro-0.1": .1, "ouro-0.25": .25, "ouro-0.5": .5}
ARMS = [*ALPHAS, "llama4-intact", "llama4-cut"]
GRID = (1, 2, 3, 4, 6, 8, 16, 32, 64)
BANK = [json.loads(s) for s in (GROWTH / "prompts.jsonl").read_text().splitlines()]
assert hashlib.sha256((GROWTH / "prompts.jsonl").read_bytes()).hexdigest() == "dd2590f9eab486ef7ce602ce034afcc55c867684e86b2e82e8915c605732bbe9"


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def archived_screen(model):
    archive = SWAP / "question-swap-results.zip"
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == "6dd21c80dc464b5d8d4b7609bc76828375dbdb7cb09c0ee867b8290900169889"
    with ZipFile(archive) as z:
        return json.loads(z.read(f"raw/{model}/p2-screen.json"))


def model_for(arm):
    return arm.split("-")[0]

