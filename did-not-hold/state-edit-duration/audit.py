"""Recompute summary.json from raw records and check raw hashes. Usage: python audit.py [--write-hashes]."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
from analyze import build

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"
FILES = ["regular/gate.json", "llama4/gate.json", "regular/measure.json", "llama4/measure.json", "regular/explore.json", "llama4/explore.json"]


def digests():
    return {f: sha256((RAW / f).read_bytes()).hexdigest() for f in FILES}


if "--write-hashes" in sys.argv:
    (ROOT / "raw.sha256").write_text("".join(f"{h}  raw/{f}\n" for f, h in digests().items()))
want = {line.split()[1][4:]: line.split()[0] for line in (ROOT / "raw.sha256").read_text().splitlines()}
assert want == digests(), "raw hashes differ"
fresh = json.dumps(build(), indent=1, sort_keys=True) + "\n"
assert fresh == (ROOT / "summary.json").read_text(), "summary.json differs from a fresh build"
for f in ("regular", "llama4"):
    rows = json.loads((RAW / f / "measure.json").read_text())["rows"]
    assert all(set(v["outcome"] for k, v in r.items() if isinstance(v, dict)) <= {"original", "counterfactual", "other"} for r in rows)
print("Verified raw hashes and summary.json.")
