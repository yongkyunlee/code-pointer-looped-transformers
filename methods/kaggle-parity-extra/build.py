"""Prepare the private notebook and its lossless Mac-state dataset."""
import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path
import textwrap
import zlib

HERE = Path(__file__).resolve().parent


def build(models=(), output=HERE/"kaggle-parity-extra.ipynb"):
    cells=[]
    def cell(kind,src):
        item=dict(cell_type=kind,id=f"k6-{len(cells)}",metadata={},source=src.splitlines(True))
        if kind=="code":
            item.update(execution_count=None,outputs=[])
        cells.append(item)
    cell("markdown","# K6 · Native-depth Mac and Kaggle parity\n\nUse a private notebook with Internet and GPU T4 ×2. Run all cells. The output is `/kaggle/working/kaggle-parity-extra-device.zip`.")
    cell("code","""import base64, hashlib, os, pathlib, subprocess, sys, tempfile, time, zlib
os.environ["K6_START"] = str(time.time())
temp = pathlib.Path("/kaggle/temp")
temp.mkdir(exist_ok=True)
src = pathlib.Path(tempfile.mkdtemp(dir=temp, prefix="k6-"))
(src / "states").mkdir()
def unpack(name, digest, data):
    decoded = zlib.decompress(base64.b64decode(data))
    assert hashlib.sha256(decoded).hexdigest() == digest
    (src / name).write_bytes(decoded)
""")
    for name in ("worker.py","launch.py","models.json","prompts.json","packages.json","constraints.json","archive-references.json",
                 "PREREGISTRATION.md"):
        b=(HERE/name).read_bytes()
        encoded=base64.b64encode(zlib.compress(b,6)).decode()
        lines="\n".join(textwrap.wrap(encoded, width=10000,break_on_hyphens=False))
        cell("code",f"unpack({name!r}, {sha256(b).hexdigest()!r}, '''\n{lines}\n''')")
    banks = []
    with (HERE/"states/k6-initial-states.bin").open("wb") as state_file:
        for model in ("parcae", "huginn"):
            data = (HERE/"states"/f"{model}.npz").read_bytes()
            banks.append((model, len(data), sha256(data).hexdigest()))
            state_file.write(data)
    cell("code", f"""inputs = list(pathlib.Path('/kaggle/input').rglob('k6-initial-states.bin'))
assert len(inputs) == 1, 'Attach the private K6 Initial States dataset.'
with inputs[0].open('rb') as stream:
    for name, size, digest in {banks!r}:
        data = stream.read(size)
        assert hashlib.sha256(data).hexdigest() == digest, name
        (src / 'states' / (name + '.npz')).write_bytes(data)
    assert not stream.read(1)
""")
    cell("code",f'subprocess.run([sys.executable, "-Bu", str(src / "launch.py"), *{list(models)!r}], check=True)')
    contents=dict(nbformat=4,nbformat_minor=5,cells=cells,metadata=dict(
        kernelspec=dict(name="python3",language="python",display_name="Python 3"),
        kaggle=dict(accelerator="nvidiaTeslaT4",isGpuEnabled=True,isInternetEnabled=True,
                    language="python",sourceType="notebook")))
    output.write_text(json.dumps(contents,indent=1)+"\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=("parcae","dory","huginn","nanbeige"), default=[])
    parser.add_argument("--out", type=Path, default=HERE/"kaggle-parity-extra.ipynb")
    args=parser.parse_args()
    build(args.models, args.out)
