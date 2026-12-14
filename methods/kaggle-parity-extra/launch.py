"""Run four isolated installs on Kaggle. Each output survives independent worker failures."""
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import traceback
from zipfile import ZipFile, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
WORK = Path("/kaggle/working")
OUT = WORK/"k6"/"raw"
T0 = float(os.environ.get("K6_START",time.time()))


def run(uv, env, name, folder, log, fallback):
    specs = json.loads((HERE/"packages.json").read_text())[name]
    python = str(folder/"env/bin/python")
    env = dict(env,HF_HOME=str(folder/"hf"), HF_HUB_DISABLE_PROGRESS_BARS="1",
               TOKENIZERS_PARALLELISM="false", PYTHONNOUSERSITE="1")
    def call(cmd):
        subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,env=env,check=True)
    call([uv,"venv","--python","3.12.16",str(folder/"env")])
    call([uv,"pip","install","--python",python,"torch==2.11.0",
          "--index-url","https://download.pytorch.org/whl/cu126"])
    constraints=json.loads((HERE/"constraints.json").read_text())[name]
    constraint_file=folder/"m0-constraints.txt"
    constraint_file.write_text("\n".join(constraints)+"\n")
    call([uv,"pip","install","--python",python,"--constraint",str(constraint_file),*specs])
    # Linux-only CUDA packages have no Mac counterpart. Check every shared dependency.
    check = """import importlib.metadata as md, sys
for line in open(sys.argv[1]):
    package, wanted = line.strip().split("==")
    try:
        actual = md.version(package)
    except md.PackageNotFoundError:
        continue
    assert actual.split("+")[0] == wanted, (package, actual, wanted)
"""
    call([python,"-c",check,str(constraint_file)])
    cmd = [python,"-Bu",str(HERE/"worker.py"),"kaggle",name,str(OUT)]
    call(cmd+(["--fallback"] if fallback and name=="huginn" else []))


def main():
    import torch
    cards=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    if not WORK.is_dir() or len(cards)!=2 or any("T4" not in c for c in cards):
        raise RuntimeError(f"Select Kaggle GPU T4 ×2. Visible hardware: {cards}")
    OUT.mkdir(parents=True,exist_ok=True)
    logs=OUT/"kaggle-logs"
    logs.mkdir(exist_ok=True)
    temp=Path("/kaggle/temp")
    temp.mkdir(exist_ok=True)
    models=sys.argv[1:] or ["parcae","dory","huginn","nanbeige"]
    manifest=json.loads((HERE/"packages.json").read_text())
    assert len(models)==len(set(models)) and set(models)<=manifest.keys()
    env=dict(os.environ,UV_CACHE_DIR=str(temp/"k6-wheels"),UV_LINK_MODE="hardlink",
             UV_PYTHON_INSTALL_DIR=str(temp/"k6-interpreters"))
    env.pop("PYTHONPATH",None)
    codes={}
    try:
        with tempfile.TemporaryDirectory(dir=temp) as work:
            with (logs/"bootstrap.log").open("w") as log:
                subprocess.run([sys.executable,"-m","pip","install","--target",work,"uv==0.13.10"],
                               env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
            uv=str(Path(work)/"bin/uv")
            for name in models:
                print("K6",name,flush=True)
                with tempfile.TemporaryDirectory(dir=temp) as folder, (logs/(name+".log")).open("w") as log:
                    try:
                        run(uv, env, name, Path(folder), log, os.environ.get("K6_FALLBACK")=="1")
                        codes[name]="complete"
                    except Exception:
                        traceback.print_exc(file=log)
                        codes[name]="error"
                        log.flush()
                        print("Worker failed",name,flush=True)
                        print((logs/(name+".log")).read_text(errors="replace")[-4000:],flush=True)
    except Exception:
        (logs/"setup-error.log").write_text(traceback.format_exc())
    finally:
        info=dict(cards=cards,seconds=time.time()-T0,workers=codes,
                  source_sha256={f.name:sha256(f.read_bytes()).hexdigest() for f in HERE.glob("*") if f.is_file()})
        info["device_hours"]=len(cards)*info["seconds"]/3600
        (OUT/"kaggle-run.json").write_text(json.dumps(info,indent=2)+"\n")
        dest=WORK/"kaggle-parity-extra-device.zip"
        with ZipFile(dest.with_suffix(".tmp"),"w",ZIP_DEFLATED,compresslevel=2) as z:
            for f in sorted(OUT.rglob("*")):
                if f.is_file():
                    z.write(f,"raw/"+str(f.relative_to(OUT)))
        dest.with_suffix(".tmp").replace(dest)
        print(dest, dest.stat().st_size, sha256(dest.read_bytes()).hexdigest(),codes,flush=True)
    if any(codes.get(m)!="complete" for m in models):
        print("INCOMPLETE: inspect worker logs in the saved device ZIP.", flush=True)


if __name__=="__main__":
    main()
