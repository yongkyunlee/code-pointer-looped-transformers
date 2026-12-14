"""Bundle raw records, logs, sources and first-attempt sources for offline reproduction."""
import json
from hashlib import sha256
from pathlib import Path
import subprocess
from zipfile import ZipFile,ZIP_DEFLATED

BASE=Path(__file__).resolve().parent
FIRST="21e1e25"
def main():
    archive=BASE/"question-swap-results.zip"
    files={}
    for pat in ("*.py","*.md","models.json","*.jsonl"):
        for p in BASE.glob(pat):files["source/"+p.name]=p.read_bytes()
    for p in (BASE/"raw").rglob("*"):
        if p.is_file() and not p.name.endswith(".partial"):files[str(p.relative_to(BASE))]=p.read_bytes()
    for name in ("adapter.py","attention.py","gates.py","measure.py","run.py"):
        files["first-run-source/"+name]=subprocess.check_output(["git","show",FIRST+":experiments/loop-transformer/question-swap/"+name],cwd=BASE)
    for name in ("summary.json","paris-tokyo.png","latency.png","recovery.png"):
        files[name]=(BASE/name).read_bytes()
    hashes={n:sha256(b).hexdigest() for n,b in files.items()}
    files["manifest.json"]=(json.dumps(hashes,sort_keys=True,indent=2)+"\n").encode()
    with ZipFile(archive.with_suffix(".partial"),"w",compression=ZIP_DEFLATED,compresslevel=6) as z:
        for name,b in sorted(files.items()):z.writestr(name,b)
    archive.with_suffix(".partial").replace(archive)
    (BASE/(archive.name+".sha256")).write_text(sha256(archive.read_bytes()).hexdigest()+"  "+archive.name+"\n")
if __name__=="__main__":main()
