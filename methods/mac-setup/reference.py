"""Read the original Kaggle ZIPs and check their identity before measuring or scoring."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
PINS = json.loads((ROOT / "models.json").read_text())
ARCHIVES = {
    "00zi": ("ouro-depth-sweep", "b4847e534091605fc6b98198f7e4b9f1828b557db664d49aa8e15df8f3152dfb"),
    "00zv": ("sibling-completions", "a1c95d7a8b4e3a9ac2ed74c29f9a80b6131d371a2ff3112b4e1af053dc37bc42"),
    "00zm": ("trained-depth-sweep", "6a6fb992127f6bd865ee088c15c1e4a3de40a47d703170102da395794ca3ecd8"),
}

def archive(name):
    folder, expected = ARCHIVES[name]
    path = ROOT.parent / folder / (folder + "-results.zip")
    with path.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == expected, path
    return ZipFile(path)

def records(z, path):
    return [json.loads(line) for line in z.read(path).splitlines()]

def grid(model):
    with archive("00zi") as z:
        data = records(z, model+".jsonl")
        receipt = json.loads(z.read(model+"-receipt.json"))
    assert receipt["revision"] == PINS[model]["revision"]
    prompts = [r for r in data if r["kind"] == "prompt"]
    assert len(prompts) == len({r["prompt_id"] for r in prompts}) == 20
    assert all(hashlib.sha256(r["text"].encode()).hexdigest() == receipt["prompts_sha256"][r["prompt_id"]] for r in prompts)
    return prompts, {
        (r["arm"], r["depth"], r["prompt_id"], r["kind"]): r for r in data
        if r.get("seed") == 17 and r["kind"] in ("generation","trace")
    }

def siblings(model):
    with archive("00zv") as z:
        prompts = records(z, "source/prompts.jsonl")
        rows = records(z, f"raw/{model}.jsonl")
    assert len(prompts) == 88 and all(r["revision"] == PINS[model]["revision"] for r in rows)
    return prompts, {(r["depth"],r["id"]): r for r in rows}

def native_digits():
    with archive("00zm") as z:
        rows = [r for r in records(z,"raw/llama4.jsonl") if r["depth"] == 4]
    assert len(rows) == 320 and all(r["revision"] == PINS["llama4"]["revision"] for r in rows)
    return rows
