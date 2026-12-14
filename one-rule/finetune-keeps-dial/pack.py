"""Bundle audit inputs, measurements, source and figures with an entry manifest."""
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT=Path(__file__).resolve().parent
FILES=("PREREGISTRATION.md","models.json","data.py","m0_sibling.py","worker.py","run.py","audit.py",
       "figures.py","verify_adapters.py","README.md","pack.py","summary.json","llama4-heatmap.png","regular-heatmap.png")


def main():
    target=ROOT/"finetune-keeps-dial-results.zip"
    entries=[ROOT/name for name in FILES]+sorted((ROOT/"raw").glob("*"))
    assert all(p.is_file() and not p.name.endswith(".tmp") for p in entries)
    manifest={}
    with ZipFile(target.with_suffix(".tmp"),"w",compression=ZIP_DEFLATED,compresslevel=7) as z:
        for p in entries:
            key=p.relative_to(ROOT).as_posix()
            data=p.read_bytes()
            manifest[key]=hashlib.sha256(data).hexdigest()
            z.writestr(key,data)
        z.writestr("manifest.json",json.dumps(manifest,indent=2,sort_keys=True)+"\n")
    target.with_suffix(".tmp").replace(target)
    print(target.name,hashlib.sha256(target.read_bytes()).hexdigest(),len(entries),"entries")


if __name__=="__main__":
    main()
