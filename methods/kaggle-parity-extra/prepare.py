"""Freeze the archived inputs and the observations available for those inputs."""
from pathlib import Path
from hashlib import sha256
import json
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODELS = ("huginn", "nanbeige", "parcae", "dory")


def write(name, obj):
    (HERE / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def member(z, file):
    return json.loads(z.read(file))


def prepare():
    m0, m1, m5 = (ROOT / d for d in ("mac-setup", "question-swap", "growth-and-break"))
    specs = json.loads((m0 / "models.json").read_text())
    archives = {}
    panel = {m: [] for m in MODELS}
    archive_refs = {}
    locks = {}
    constraints = {}
    with ZipFile(m0 / "mac-setup-results.zip") as z:
        base = member(z, "raw/smoke-parcae-float32.json")["prompts"]
        for m in MODELS:
            locks[m] = []
            lines = z.read(f"raw/packages-{specs[m]['venv']}.txt").decode().splitlines()
            constraints[m] = [line for line in lines if "==" in line]
            for line in lines:
                package = line.split("==")[0].split(" @ ")[0]
                if package in {"torch","transformers","accelerate","huggingface-hub","tokenizers",
                               "safetensors","sentencepiece","protobuf","numpy","packaging",
                               "parcae-lm","ninja","einops"}:
                    if package != "parcae-lm" or m == "parcae":
                        locks[m].append(line)
            for style in (["smoke", "chat"] if m == "nanbeige" else ["smoke"]):
                saved = [] if m == "huginn" else member(z, f"raw/{style}-{m}-float32.json")["prompts"]
                for i, row in enumerate(base):
                    key = f"m0-{style}-{i+1}"
                    panel[m].append(dict(id=key, group="M0 "+style, text=row["prompt"], style=style, seed=17))
                    if saved:
                        s = saved[i]
                        archive_refs[f"{m}/{key}"] = dict(input_ids=s["input_ids"], ids=s["ids"], kind="complete", source="M0 FP32")
    pairs = rows(m1 / "pairs.jsonl")
    with ZipFile(m1 / "question-swap-results.zip") as z:
        screen = {(r["id"], r["side"]): r for r in member(z, "raw/huginn/p1-screen.json")}
        eligible = [p for p in pairs if all(screen[p["id"],s]["top"]["32"] == screen[p["id"],s]["gold"]
                                            for s in ("old", "new"))]
        assert len(eligible) == 121 and pairs[0]["id"] == "capital-000" and pairs[0] not in eligible
        for p in eligible[:20] + [pairs[0]]:
            for s in ("old", "new"):
                rid = f"m1-{p['id']}-{s}"
                a = screen[p["id"],s]
                panel["huginn"].append(dict(id=rid, group="M1 display" if p==pairs[0] else "M1 eligible",
                                            text=p[s], style="plain", seed=p["seed"]))
                archive_refs[f"huginn/{rid}"] = dict(input_ids=a["ids"], ids=[a["top"]["32"]],
                                                      kind="top1", source="M1 FP16")
    growth = rows(m5 / "prompts.jsonl")
    with ZipFile(m5 / "growth-and-break-results.zip") as z:
        for m in MODELS:
            tok = member(z, f"raw/{m}/tokens.json")
            file = f"raw/{m}/answers/d{specs[m]['native_depth']:02d}.json"
            answers = {r["id"]: r for r in member(z, file)} if file in z.namelist() else {}
            # The M5 native clozes also overlap some M0 and M1 prompt strings.
            for p in growth:
                if m in ("huginn", "nanbeige"):
                    rid = "m5-"+p["id"]
                    panel[m].append(dict(id=rid, group="M5 clean", text=p["text"],
                                         style="growth-chat" if m=="nanbeige" else "plain", seed=17))
                    archive_refs[f"{m}/{rid}"] = dict(input_ids=tok[p["id"]], source="M5 FP32", kind="input")
                if p["id"] in answers:
                    a = answers[p["id"]]
                    for case in panel[m]:
                        if case["text"] != p["text"] or case["style"] in ("chat","growth-chat"):
                            continue
                        key = f"{m}/{case['id']}"
                        ref = archive_refs.setdefault(key, dict(input_ids=tok[p["id"]], kind="input", source="M5 FP32"))
                        ref["m5"] = dict(ids=a["tokens"], stop=a["stop"], source_id=p["id"], seed=17)
    for src in (m0/"models.json", m0/"mac-setup-results.zip", m1/"pairs.jsonl",
                m1/"question-swap-results.zip", m5/"prompts.jsonl", m5/"growth-and-break-results.zip"):
        archives[str(src.relative_to(ROOT))] = sha256(src.read_bytes()).hexdigest()
    assert [len(panel[m]) for m in MODELS] == [145,106,3,3]
    write("models.json", {m: specs[m] for m in MODELS})
    write("packages.json", locks)
    write("constraints.json", constraints)
    write("prompts.json", panel)
    write("archive-references.json", archive_refs)
    write("m0-local-smoke.json", json.loads((m0/"parity.json").read_text())["local_smoke"])
    write("sources.json", archives)


if __name__ == "__main__":
    prepare()
