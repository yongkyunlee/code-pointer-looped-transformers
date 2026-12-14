"""Package raw evidence and the executed runner with member hashes."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def bundle(raw, out):
    root = Path(__file__).resolve().parent
    expected = {p for p in raw.rglob("*") if p.is_file() and "__pycache__" not in p.parts}
    if any(p.suffix == ".part" for p in expected):
        raise ValueError("Incomplete sweep file")
    files = {f"raw/{p.relative_to(raw).as_posix()}":p for p in expected}
    env = json.loads((raw/"sweep-env.json").read_text())
    for file,digest in env["runner_sha256"].items():
        path = root/file
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
        files["runner/"+file] = path
    if (raw/"zero-noise.json").exists():
        files["runner/sham.py"] = root/"sham.py"
    files["runner/PREREGISTRATION.md"] = root/"PREREGISTRATION.md"
    # run.py writes its environment immediately before loading its first model.
    # The final log write follows the last synchronized output of the last fit.
    clocks = {phase: dict(start_utc_epoch=(raw/(phase+"-env.json")).stat().st_mtime,
                          finish_utc_epoch=(raw/(phase+".log")).stat().st_mtime)
              for phase in ("gate","sweep")}
    manifest = {}
    tmp = out.with_suffix(".partial")
    with ZipFile(tmp,"w",compression=ZIP_DEFLATED,compresslevel=6) as z:
        for member,path in sorted(files.items()):
            data = path.read_bytes()
            z.writestr(member,data)
            manifest[member] = hashlib.sha256(data).hexdigest()
        payload = json.dumps(clocks,indent=1).encode()
        z.writestr("timing.json",payload)
        manifest["timing.json"] = hashlib.sha256(payload).hexdigest()
        z.writestr("manifest.json",json.dumps(manifest,sort_keys=True,indent=1)+"\n")
    tmp.replace(out)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("raw",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    bundle(args.raw,args.out)
