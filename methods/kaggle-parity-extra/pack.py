"""Archive raw evidence, matched states and reproduction inputs without duplicating the notebook."""
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import io

import numpy as np

HERE=Path(__file__).resolve().parent
DEST=HERE/"kaggle-parity-extra-results.zip"


def pack():
    sources=("m0-local-smoke.json","models.json","packages.json","constraints.json","prompts.json","archive-references.json","sources.json",
             "PREREGISTRATION.md","README.md","prepare.py","worker.py","launch.py","run_mac.py","build.py",
             "audit.py","figure.py","pack.py","import_device.py","kernel-metadata.json","summary.json","parity.json","agreement.png")
    files=[HERE/f for f in sources]
    for d in ("raw","states"):
        files.extend(p for p in sorted((HERE/d).rglob("*")) if p.is_file() and p.name!="k6-initial-states.bin")
    with ZipFile(DEST.with_suffix(".tmp"),"w",ZIP_DEFLATED,compresslevel=5) as z:
        for p in files:
            name=str(p.relative_to(HERE))
            if p.name.endswith(".planes.npy") and p.with_name(p.name.removesuffix(".planes.npy")+".npy").is_file():
                continue
            if p.parent.name=="logits" and p.suffix==".npy" and not p.name.endswith(".planes.npy"):
                # Group equal-significance bytes before DEFLATE. All FP32 bits survive.
                a=np.load(p,allow_pickle=False)
                assert a.dtype==np.dtype("<f4") and a.ndim==1
                planes=np.ascontiguousarray(a.view("u1").reshape(-1,4).T)
                buf=io.BytesIO()
                np.save(buf,planes,allow_pickle=False)
                z.writestr(name[:-4]+".planes.npy",buf.getvalue())
            else:
                z.write(p,name)
    DEST.with_suffix(".tmp").replace(DEST)
    hashes={}
    def digest(p):
        hashes[p.name]=sha256(p.read_bytes()).hexdigest()
    digest(DEST)
    if DEST.stat().st_size>100*1024*1024-2048:
        with DEST.open("rb") as f:
            num=0
            while chunk:=f.read(60*1024*1024):
                num+=1
                part=HERE/f"{DEST.name}.part{num:02d}"
                part.write_bytes(chunk)
                digest(part)
    (HERE/"checksums.sha256").write_text("".join(f"{h}  {k}\n" for k,h in hashes.items()))
    print(DEST.stat().st_size,hashes)


if __name__=="__main__":
    pack()
