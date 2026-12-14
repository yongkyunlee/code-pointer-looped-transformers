"""Check raw hashes and rebuild summary.json. Usage: python audit.py [--write-hashes]."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from analyze import build

ROOT = Path(__file__).resolve().parent
files = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "raw").rglob("*.json"))
digest = {f: sha256((ROOT / f).read_bytes()).hexdigest() for f in files}
if "--write-hashes" in sys.argv:
    (ROOT / "raw.sha256").write_text("".join(f"{h}  {f}\n" for f, h in digest.items()))
want = {l.split()[1]: l.split()[0] for l in (ROOT / "raw.sha256").read_text().splitlines()}
assert want == digest, "raw hashes differ"
assert json.dumps(build(), indent=1, sort_keys=True) + "\n" == (ROOT / "summary.json").read_text(), "summary differs"
print(f"Verified {len(files)} raw files and summary.json.")
