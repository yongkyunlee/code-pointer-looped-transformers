"""Package the complete run, including executable sources and unrounded predictions."""
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

HERE = Path(__file__).resolve().parent
ARTIFACTS = ["PREREGISTRATION.md", "dynamics.py", "run.py", "audit.py", "figures.py", "bundle.py",
             "space-time.png", "horizons.png", "summary.json", "per-step.csv"]


def main():
    files = [HERE/name for name in ARTIFACTS]
    files += sorted(p for p in (HERE/"raw").rglob("*") if p.is_file())
    archive = HERE/"dynamics-classes-results.zip"
    hashes = {}
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as z:
        for path in files:
            name = path.relative_to(HERE).as_posix()
            content = path.read_bytes()
            hashes[name] = sha256(content).hexdigest()
            z.writestr(name, content)
        z.writestr("manifest.json", json.dumps(hashes, indent=2)+"\n")
    print(f"{len(hashes)} files; {archive.stat().st_size} bytes; SHA-256 {sha256(archive.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
