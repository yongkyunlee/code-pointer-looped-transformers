"""Verify the inputs and copy the archive-pinned data and model definitions."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ARCHIVES = {
    "trained-depth-sweep": "6a6fb992127f6bd865ee088c15c1e4a3de40a47d703170102da395794ca3ecd8",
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
    lib = raw / "source"
    lib.mkdir(exist_ok=True)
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
