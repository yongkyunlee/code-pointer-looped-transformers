"""Publish the current experiment commit after checking its audited gate and capacity rows."""
import json
import os
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

from reference import PINS, ROOT

def main():
    def git(*args):
        return subprocess.check_output(["git",*args],cwd=ROOT,text=True).strip()
    in_repo=git("rev-parse","--show-prefix")
    summary=json.loads(git("show","HEAD:"+in_repo+"summary.json"))
    if not summary["gate_passed"] or set(summary["capacity"])!=set(PINS):
        raise SystemExit("The committed gate or capacity table is incomplete.")
    if not all(r["status"]=="complete" for r in summary["capacity"].values()):
        raise SystemExit("A model load or capacity measurement is still open.")
    branch=git("symbolic-ref","--short","HEAD")
    sha=git("rev-parse","HEAD")
    target=Path.home()/".venvs"/"loop-mac"/"READY"
    with NamedTemporaryFile(mode="w",dir=target.parent,prefix=".READY.",delete=False) as f:
        f.write(branch+"\n"+sha+"\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name,target)
    print(target.read_text(),end="")

if __name__=="__main__":
    main()
