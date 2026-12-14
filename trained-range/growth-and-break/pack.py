"""Bundle the inputs, source, raw measurements, receipts, audit, figures and summary."""
from hashlib import sha256
import json
from pathlib import Path
import os
from zipfile import ZIP_DEFLATED, ZipFile

from audit import rebuild

ROOT=Path(__file__).resolve().parent


def main():
    names=["PREREGISTRATION.md","models.json","prompts.jsonl","summary.json",
           "growth-and-break.png","jvp-check.png"]
    paths=[ROOT/n for n in names]+sorted(ROOT.glob("*.py"))+sorted((ROOT/"raw").rglob("*"))
    paths=[p for p in paths if p.is_file()]
    report=ROOT.parents[2]/"markdowns/recurrent-pretraining/00zzp_growth-and-break_results_claude.md"
    bundle=ROOT/"growth-and-break-results.zip"
    tmp=bundle.with_suffix(".tmp")
    with ZipFile(tmp,"w",ZIP_DEFLATED,compresslevel=7) as z:
        manifest={}
        for p in paths:
            name=p.relative_to(ROOT).as_posix()
            data=p.read_bytes()
            manifest[name]=sha256(data).hexdigest()
            z.writestr(name,data)
        writeup=report.read_bytes()
        z.writestr(report.name,writeup)
        manifest[report.name]=sha256(writeup).hexdigest()
        z.writestr("sha256.json",json.dumps(manifest,indent=2)+"\n")
    with ZipFile(tmp) as z:
        assert z.testzip() is None
        for entry,digest in json.loads(z.read("sha256.json")).items():
            assert sha256(z.read(entry)).hexdigest()==digest
    assert rebuild(tmp)==json.loads((ROOT/"summary.json").read_text())
    os.replace(tmp,bundle)
    print(bundle.name,sha256(bundle.read_bytes()).hexdigest())

if __name__=="__main__":
    main()
