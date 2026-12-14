"""Post-hoc size sensitivity using T1 checkpoints and unmodified measurement code."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
from zipfile import ZIP_DEFLATED, ZipFile


HERE = Path(__file__).resolve().parent
SOURCE = Path("/kaggle/temp/maze-recipes/src")
WORK = Path("/kaggle/working")
PRIMARY = WORK / "maze-recipes-results.zip"
PUBLISHED = "615396cff6d8471ee4f04bb35fde0cf4b05eda2bc838ccec3b6b3919cf473809"
TRAINING_COMMIT = "d6d99ab1be99b94b541f49009f2f61d6e88266fb"
RECIPES = ("random_all", "fixed4", "fixed5", "fixed16", "regular8", "regular32")
PRIMARY_SOURCES = ("train.py", "data.py", "evaluate.py", "build_demo.py", "fit_recipe.py",
                   "measure.py", "run.py", "PREREGISTRATION.md")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main(source_commit, expected_parent_sha256):
    if not re.fullmatch("[0-9a-f]{40}", source_commit):
        raise ValueError("Expected a full Git SHA for the follow-up source")
    if not re.fullmatch("[0-9a-f]{64}", expected_parent_sha256):
        raise ValueError("Expected the SHA-256 of the primary result archive")
    if not WORK.is_dir() or digest(PRIMARY) != expected_parent_sha256:
        raise ValueError(f"Primary archive absent or SHA-256 mismatch: {PRIMARY}")

    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="maze-recipes-followup-", dir="/kaggle/temp") as tmp:
        temp = Path(tmp)
        out = temp / "output"
        (out / "source").mkdir(parents=True)
        with ZipFile(PRIMARY) as archive:
            manifest = json.loads(archive.read("manifest.json"))
            if manifest["source_commit"] != TRAINING_COMMIT:
                raise ValueError("Unexpected original training commit")

            def member(name):
                contents = archive.read(name)
                if hashlib.sha256(contents).hexdigest() != manifest["sha256"][name]:
                    raise ValueError(f"Primary archive member differs from manifest: {name}")
                return contents

            SOURCE.mkdir(exist_ok=True, parents=True)
            for name in PRIMARY_SOURCES:
                contents = member(f"source/{name}")
                path = SOURCE / name
                if path.exists() and path.read_bytes() != contents:
                    raise ValueError(f"Notebook measurement source differs from primary archive: {name}")
                if not path.exists():
                    path.write_bytes(contents)
            (out / "primary-decision.json").write_bytes(member("decision.json"))
            checkpoints = {}
            for seed in (1729, 1730, 1731):
                for recipe in RECIPES:
                    stem = f"fits/{seed}-{recipe}"
                    name = stem + ".pt"
                    meta = json.loads(member(stem + ".json"))
                    if (meta["seed"] != seed or meta["recipe"] != recipe
                            or meta["source_commit"] != TRAINING_COMMIT
                            or meta["checkpoint_sha256"] != manifest["sha256"][name]):
                        raise ValueError(f"Unexpected checkpoint metadata: {name}")
                    checkpoint = temp / name
                    checkpoint.parent.mkdir(exist_ok=True)
                    checkpoint.write_bytes(member(name))
                    checkpoints[name] = meta["checkpoint_sha256"]

        # Import only after checking the original source bytes, including the
        # run.py whose dispatcher assigns a worker to each GPU.
        sys.path.insert(0, str(SOURCE))
        import run
        import torch

        cards = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        if len(cards) != 2 or not all("T4" in card for card in cards):
            raise RuntimeError(f"Select GPU T4 x2 in the Kaggle notebook: {cards}")
        runtime = dict(started_utc=run.utc(), gpus=cards, pytorch=str(torch.__version__),
                       cuda=torch.version.cuda, python=sys.version)
        for name in ("large_followup.py", "LARGE_FOLLOWUP.md"):
            shutil.copyfile(HERE / name, out / "source" / name)

        def measure(card, seed, recipe):
            stem = f"{seed}-{recipe}"
            run.job(card, "measure.py", "--checkpoint", temp / "fits" / f"{stem}.pt",
                    "--recipe", recipe, "--seed", seed, "--sizes", 33, 65, "--split", "test",
                    "--out", out / "large" / stem)

        run.dispatch(run.pairs(RECIPES), measure)
        runtime.update(finished_utc=run.utc(), elapsed_seconds=time.monotonic() - started)
        run.write_json(out / "runtime.json", runtime)
        files = sorted(p for p in out.rglob("*") if p.is_file())
        provenance = dict(source_commit=source_commit, primary_source_commit=TRAINING_COMMIT,
                          primary_zip_sha256=expected_parent_sha256, checkpoint_sha256=checkpoints,
                          sha256={str(p.relative_to(out)): digest(p) for p in files})
        run.write_json(out / "manifest.json", provenance)
        destination = WORK / "maze-recipes-large-results.zip"
        run.bundle(out, destination, [*files, out / "manifest.json"], ZIP_DEFLATED)
        print(f"Follow-up archive: {destination} sha256={digest(destination)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--expected-parent-sha256", default=PUBLISHED,
                        help="Defaults to the published primary zip; pass its new digest when replaying T1")
    main(**vars(parser.parse_args()))
