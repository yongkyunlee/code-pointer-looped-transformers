"""Verify M7 inputs and copy the archive-pinned data and model definitions."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ARCHIVES = {
    "trained-depth-sweep": "6a6fb992127f6bd865ee088c15c1e4a3de40a47d703170102da395794ca3ecd8",
    "repeat-control": "b5bb899f87787c7306b527e5ee8b813b6cbab1ac09b0b41f04ed50c13d7c16a8",
    "life-loop": "6dd480ee3346dfdef040678db0e570639b837e12de01ad9a3e97b7e587ff3d50",
}
MODELS = {
    "llama4": ("smcleish/Recurrent-Llama-3.2-train-recurrence-4", "c466903f9ab35d827438d6a3fffcca95c47a5c1e"),
    "regular": ("smcleish/Llama-3.2-non-recurrent-posttrained", "004e96ace360c1a37c08f4555227136e845087b3"),
}
SHA = "814b4f7acc435cab1a4b2c3d04deb1fa434b699a"


def archive(study):
    return BASE / study / (study + "-results.zip")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write(path, obj):
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def prepare(raw):
    assert (Path.home() / ".venvs/loop-mac/READY").is_file()
    raw.mkdir(exist_ok=True, parents=True)
    for study, digest in ARCHIVES.items():
        assert sha(archive(study).read_bytes()) == digest, study
    for study, name in [("repeat-control", "maze"), ("life-loop", "life")]:
        out = raw / (name + "-audit.json")
        args = ["--expect-commit", "8e1060ef65d2554a675b6881fc108f3d7d61ae31", "--out", str(out)] if name == "maze" else [str(out)]
        with (raw / (name + "-audit.log")).open("w") as log:
            subprocess.run([sys.executable, "audit.py", str(archive(study)), *args],
                           cwd=BASE / study, stdout=log, stderr=subprocess.STDOUT, check=True)
        obj = json.loads(out.read_text())
        assert obj["comparison_complete"] if name == "maze" else obj["verified_weight_bytes"]
    lib = raw / "source"
    lib.mkdir(exist_ok=True)
    with ZipFile(archive("repeat-control")) as z:
        for file, dest in [("source/train.py", "maze_net.py"), ("source/data.py", "data.py")]:
            (lib / dest).write_bytes(z.read(file))
    with ZipFile(archive("life-loop")) as z:
        (lib / "life_net.py").write_bytes(z.read("source/train.py"))
    for name in ["attention.py", "sibling_adapter.py"]:
        data = subprocess.check_output(["git", "show", f"{SHA}:experiments/loop-transformer/mac-setup/{name}"], cwd=HERE)
        (lib / name).write_bytes(data)
    with ZipFile(archive("trained-depth-sweep")) as z:
        corpus = z.read("raw/corpus.jsonl")
        assert sha(corpus) == "fa74443d57433f5951b181526adf25b4c28009abe7443a7384c08ea700039725"
        (raw / "corpus.jsonl").write_bytes(corpus)
        rows = [json.loads(line) for line in corpus.splitlines()]
        for model, depth in [("llama4", 4), ("regular", 1)]:
            with z.open(f"raw/{model}.jsonl") as stream:
                records = [r for line in stream if (r := json.loads(line))["depth"] == depth]
            by_id = {r["id"]: r for r in records}
            assert len(by_id) == len(records) == len(rows) == 320
            for row in rows:
                rec = by_id[row["id"]]
                assert all(rec[k] == row[k] for k in ("id", "text", "seed", "category", "gold"))
                assert rec["revision"] == MODELS[model][1]
            write(raw / (model + "-w4.json"), [by_id[row["id"]] for row in rows])
    write(raw / "inputs.json", dict(archives=ARCHIVES, models=MODELS, corpus_sha256=sha(corpus),
                                   sources={p.name: sha(p.read_bytes()) for p in lib.glob("*.py")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path)
    prepare(parser.parse_args().raw.resolve())
