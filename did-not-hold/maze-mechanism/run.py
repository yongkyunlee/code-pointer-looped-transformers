"""Run frozen maze checkpoints on the two Kaggle GPUs. No optimizer is used."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import zipfile

import torch

HERE = Path(__file__).resolve().parent
ORIGINAL_SHA = "04b974b19cf7bec718e9e3461be89dea954f61598d730b0a6811a93ec8b618e3"
ORIGINAL_COMMIT = "86c5ed505fbb68e2d1b398d84820d62964128f46"


def digest(contents):
    return hashlib.sha256(contents).hexdigest()


def pairs(archive, tied_recipe, regular_recipe):
    """Prefer final fits and select the recipe pair before checking seed coverage."""
    selected = {}
    for member in archive.namelist():
        path = Path(member)
        if path.suffix != ".pt" or "initial-fits" in path.parts:
            continue
        metadata_name = str(path.with_suffix(".json"))
        meta = json.loads(archive.read(metadata_name)) if metadata_name in archive.namelist() else {}
        if "kind" not in meta or "seed" not in meta:
            ck = torch.load(io.BytesIO(archive.read(member)), map_location="cpu", weights_only=True)
            meta.update({k: ck[k] for k in ("kind", "seed", "recipe", "source_commit") if k in ck})
        kind = meta.get("kind")
        recipe = meta.get("recipe", kind)
        if kind not in ("tied", "untied") or recipe != {"tied": tied_recipe, "untied": regular_recipe}[kind]:
            continue
        seed = int(meta["seed"])
        if (seed, kind) in selected:
            raise ValueError(f"Multiple {kind} checkpoints for seed {seed} and recipe {recipe}")
        selected[seed, kind] = (member, meta)
    seeds = sorted({s for s, _ in selected})
    if not seeds or any((s,k) not in selected for s in seeds for k in ("tied","untied")):
        raise ValueError(f"Expected one checkpoint of each selected recipe for every seed; found {list(selected)}")
    for s in seeds:
        for field in ("stream_hash", "label_stream_hash"):
            values = {selected[s,k][1].get(field) for k in ("tied","untied")}
            if len(values) != 1 or (field == "stream_hash" and None in values):
                raise ValueError(f"Cannot verify paired training {field} for seed {s}")
    return seeds, selected


def worker(path, seed, kind, out):
    import cone_stop
    import probes
    from train import Net
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck["kind"] != kind:
        raise ValueError("Checkpoint and manifest architectures differ")
    torch.manual_seed(seed)
    initial = Net(kind, ck["width"]).eval()
    trained = Net(kind, ck["width"]).eval()
    trained.load_state_dict(ck["state"], strict=True)
    probes.run(trained.cuda(), initial.cuda(), seed, kind, out)
    cone_stop.run(trained, seed, kind, out)
    print(f"Completed {seed} {kind}", flush=True)


def execute(args):
    gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    if len(gpus) != 2 or not all("T4" in name for name in gpus) or not Path("/kaggle/working").is_dir():
        raise RuntimeError(f"Select Kaggle GPU T4 x2. GPUs visible: {gpus}")
    archive_digest = digest(args.zip.read_bytes())
    if args.sha256 and args.sha256 != archive_digest:
        raise ValueError("Input zip does not match configured SHA-256")
    original = archive_digest == ORIGINAL_SHA
    outzip = Path("/kaggle/working/maze-mechanism-results.zip")
    with TemporaryDirectory(dir="/kaggle/temp") as folder, zipfile.ZipFile(args.zip) as z:
        tmp = Path(folder)
        result = tmp / "result"
        source = result / "source"
        source.mkdir(parents=True)
        for p in HERE.iterdir():
            if p.suffix in (".py",".md"):
                shutil.copyfile(p, source / p.name)
        seeds, checks = pairs(z, args.tied, args.regular)
        if original and seeds != [1729, 1730, 1731]:
            raise ValueError("Original final fits missing")
        manifest = dict(checkpoint_zip=args.zip.name, checkpoint_zip_sha256=archive_digest,
                        torch=str(torch.__version__), gpus=gpus, seeds=seeds, checkpoints=[],
                        source={p.name:digest(p.read_bytes()) for p in source.iterdir()})
        with ThreadPoolExecutor(max_workers=2) as pool:
            for seed in seeds:
                jobs = []
                for gpu, kind in enumerate(("tied", "untied")):
                    member, meta = checks[seed, kind]
                    payload = z.read(member)
                    sha = digest(payload)
                    if meta.get("checkpoint_sha256", sha) != sha:
                        raise ValueError(f"Checkpoint hash mismatch: {member}")
                    commit = ORIGINAL_COMMIT if original else args.commit or meta.get("source_commit", "")
                    if len(commit) != 40 or any(c not in "0123456789abcdef" for c in commit):
                        raise ValueError("Set the source commit SHA for the alternate archive")
                    out = result / f"{seed}-{kind}"
                    out.mkdir()
                    path = tmp / f"{seed}-{kind}.pt"
                    path.write_bytes(payload)
                    manifest["checkpoints"].append(dict(seed=seed, kind=kind, member=member,
                        sha256=sha, commit=commit, stream_hash=meta["stream_hash"], recipe=meta.get("recipe", kind)))
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="1",
                               MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
                    jobs.append(pool.submit(subprocess.run,[sys.executable,"-u",str(HERE / "run.py"),
                        "--worker", str(path), str(seed), kind, str(out)],env=env,check=True))
                for job in jobs:
                    job.result()
        (result / "manifest.json").write_text(json.dumps(manifest, indent=2))
        completed = shutil.make_archive(str(tmp / "complete"), "zip", result)
        shutil.copyfile(completed, outzip)
    print(outzip, digest(outzip.read_bytes()), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", nargs=4)
    ap.add_argument("--zip", type=Path)
    ap.add_argument("--tied", default="tied")
    ap.add_argument("--regular", default="untied")
    ap.add_argument("--sha256")
    ap.add_argument("--commit")
    args = ap.parse_args()
    if args.worker:
        p, s, k, out = args.worker
        worker(p, int(s), k, Path(out))
    else:
        execute(args)
