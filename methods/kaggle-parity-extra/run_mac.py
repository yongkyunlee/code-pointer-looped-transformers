"""Use the M0 venv assigned to each model. Keep the Apple GPU exclusive."""
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
specs = json.loads((HERE/"models.json").read_text())
for name in sys.argv[1:] or ("parcae","dory","huginn","nanbeige"):
    out=HERE/"raw"/"mac"/name
    out.mkdir(parents=True,exist_ok=True)
    python=Path.home()/".venvs"/specs[name]["venv"]/"bin/python"
    with (out/"worker.log").open("a") as log:
        result=subprocess.run([str(python),"-Bu",str(HERE/"worker.py"),"mac",name,str(HERE/"raw")],
                              stdout=log,stderr=subprocess.STDOUT,
                              env=dict(os.environ,HF_HUB_OFFLINE="1",TOKENIZERS_PARALLELISM="false"))
    print(name,result.returncode,flush=True)
