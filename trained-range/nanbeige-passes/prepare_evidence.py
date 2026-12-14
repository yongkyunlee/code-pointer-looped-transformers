"""Authenticate a completed Kaggle evidence bundle against the executed Git revision.

Example: python prepare_evidence.py nanbeige-passes-results.zip \
    --source-revision <git-sha> --run-url <kaggle-version-url> --out results
Requires NumPy and Pillow. All extracted raw files live in a temporary directory.
"""
import argparse
import ast
from collections import Counter, defaultdict
import hashlib
from itertools import groupby
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import zipfile

from audit import summarize, validated_rows, write_csv
from build import FILES
from figure import depth_figure, load, sensitivity_figure, task_figure
from reference_audit import audit_reference, PROBES

HERE = Path(__file__).resolve().parent
REPO_PATH = "experiments/loop-transformer/nanbeige-passes"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git(*args):
    return subprocess.check_output(["git", "-C", str(HERE), *args])


def constants(path):
    # Inspect pinned source without importing Torch or executing the model code.
    values = {}
    for stmt in ast.parse(path.read_text()).body:
        if isinstance(stmt, ast.Assign) and isinstance(stmt.targets[0], ast.Name):
            key = stmt.targets[0].id
            if key in ("REPO", "REVISION", "MODEL_CODE_SHA256", "CONFIG_CODE_SHA256", "DEPS"):
                values[key] = ast.literal_eval(stmt.value)
    return values


def extract_and_verify(archive, stage, revision):
    names = {"run.json"} | {f"source/{name}" for name in FILES}
    for shard in (0, 1):
        names.update((f"raw-{shard}.jsonl", f"worker-{shard}.log", f"gate-{shard}/ready",
                      f"gate-{shard}/reference.json", f"gate-{shard}/reference-logits.npz"))
    with zipfile.ZipFile(archive) as bundle:
        items = bundle.infolist()
        if len(items) != len(set(x.filename for x in items)):
            raise ValueError("Duplicate archive members")
        # Check success before interpreting an intentionally smaller failure bundle.
        run = json.loads(bundle.read("run.json"))
        if run.get("complete") is not True or run.get("statuses") != [0, 0]:
            raise ValueError("The Kaggle run did not finish both workers")
        if set(bundle.namelist()) != names:
            raise ValueError(f"Archive member mismatch: {sorted(set(bundle.namelist()) ^ names)}")
        for name in sorted(names):
            dest = stage / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(name) as src, dest.open("wb") as out:
                shutil.copyfileobj(src, out)
    manifest = {n: {"bytes": (stage/n).stat().st_size, "sha256": sha256(stage/n)} for n in sorted(names)}
    source_hashes = {}
    for name in FILES:
        recorded = manifest[f"source/{name}"]["sha256"]
        historical = git("show", f"{revision}:{REPO_PATH}/{name}")
        if recorded != hashlib.sha256(historical).hexdigest():
            raise ValueError(f"Archived {name} disagrees with executed revision {revision}")
        source_hashes[name] = recorded
    if source_hashes != run["sources"]:
        raise ValueError("Run manifest disagrees with the archived source files")
    # Local reruns must apply the same generators, parser, reference metrics and
    # thresholds. Record separate hashes for the local reporting/plotting code.
    for name in ("task_suite.py", "w6_tasks.py", "reference_audit.py"):
        if sha256(HERE / name) != source_hashes[name]:
            raise ValueError(f"Local {name} differs from the executed revision")
    if constants(stage / "source/launch.py")["DEPS"] != run["deps"]:
        raise ValueError("Dependency pins disagree with the launcher")
    if len(run["cards"]) != 2 or any("T4" not in card for card in run["cards"]):
        raise ValueError("Evidence does not identify two Tesla T4 GPUs")
    return run, manifest


def validate_shards(stage, run):
    pin = constants(stage / "source/model.py")
    refs = []
    paths = []
    for shard, card in enumerate(run["cards"]):
        report = audit_reference(stage / f"gate-{shard}")
        required = {"repo": pin["REPO"], "revision": pin["REVISION"], "gpu": card,
                    "visible_devices": str(shard), "transformers": "4.45.1",
                    "model_source_sha256": pin["MODEL_CODE_SHA256"], "torch": run["torch"],
                    "config_source_sha256": pin["CONFIG_CODE_SHA256"], "probes": list(PROBES)}
        for name, value in required.items():
            if report[name] != value:
                raise ValueError(f"Gate {shard} {name} differs from the pinned run")
        for key, check in sorted(report["checks"].items()):
            refs.append(dict(shard=shard, comparison=key, **check))
        path = stage / f"raw-{shard}.jsonl"
        with path.open() as handle:
            for line in handle:
                raw = json.loads(line)
                if (raw["seed"] - 1729) % 2 != shard:
                    raise ValueError(f"{raw['prompt_id']}: assigned to the wrong GPU")
        paths.append(path)
    return pin, refs, validated_rows(paths)


def format_diagnostics(stage, dest):
    """Post hoc, descriptive first-line and emitted-token counts; no rescoring."""
    counts = defaultdict(Counter)
    rows = []
    for shard in (0, 1):
        with (stage / f"raw-{shard}.jsonl").open() as handle:
            rows.extend(json.loads(line) for line in handle)
    for row in rows:
        ids = row["token_ids"]
        longest = max(sum(1 for _ in group) for _, group in groupby(ids))
        line = row["response"].strip()
        indicators = dict(n=1, exact=row["scores"]["exact"], valid_json=row["scores"]["valid_json"],
                          starts_fence=line.startswith("```"), json_fence_line=line.lower() == "```json",
                          starts_based_on=line.startswith("Based on"), repeat8=longest >= 8,
                          all_48_identical=len(ids) == longest == 48,
                          stop_newline=row["stop"] == "newline", stop_eos=row["stop"] == "eos",
                          stop_limit=row["stop"] == "limit")
        for family in ("all", row["family"]):
            for wording in ("all", row["wording"]):
                counts[row["passes"], family, wording].update(indicators)
    write_csv(dest / "format-diagnostics.csv",
              [dict(passes=dep, family=family, wording=wording, **counts[dep, family, wording])
               for dep, family, wording in sorted(counts)])
    # Outcome-selected illustration: first matching prompt by lexical prompt ID.
    eligible = [r["prompt_id"] for r in rows if r["family"] == "w6" and r["wording"] == "direct"
                and r["passes"] == 2 and r["scores"]["exact"]]
    pid = min(eligible) if eligible else None
    example = sorted((r for r in rows if r["prompt_id"] == pid), key=lambda r: r["passes"])
    fields = ("passes", "response", "token_ids", "stop", "scores")
    card = dict(selection="Lexicographically first W6 direct prompt exact at two passes",
                prompt_id=pid, prompt=example[0]["prompt"] if example else None,
                target=example[0]["target"] if example else None,
                generations=[{k: r[k] for k in fields} for r in example])
    (dest / "example.json").write_text(json.dumps(card, ensure_ascii=False, indent=2) + "\n")


def prepare(archive, out, revision, run_url):
    revision = git("rev-parse", "--verify", revision + "^{commit}").decode().strip()
    with TemporaryDirectory() as tmp:
        stage = Path(tmp)
        run, manifest = extract_and_verify(archive, stage, revision)
        pin, refs, rows = validate_shards(stage, run)
        out.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=out) as pending:
            dest = Path(pending)
            summarize(rows, dest)
            format_diagnostics(stage, dest)
            write_csv(dest / "reference-checks.csv", refs)
            stats = load(dest / "estimates.csv")
            for plot in (depth_figure, sensitivity_figure, task_figure):
                plot(stats, dest)
            provenance = dict(archive=archive.name, archive_bytes=archive.stat().st_size,
                              archive_sha256=sha256(archive), run_url=run_url,
                              executed_revision=revision, checkpoint=pin["REPO"],
                              checkpoint_revision=pin["REVISION"], rows=len(rows),
                              reference_comparisons=len(refs), run=run, members=manifest,
                              local_analysis={p: sha256(HERE / p) for p in
                                              ("prepare_evidence.py", "reference_audit.py",
                                               "w6_tasks.py", "task_suite.py", "audit.py", "figure.py")})
            (dest / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
            for path in sorted(dest.iterdir(), key=lambda p: (p.name == "provenance.json", p.name)):
                os.replace(path, out / path.name)
    print(f"Verified {len(rows)} generations and {len(refs)} reference comparisons. Wrote {out}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--source-revision", required=True, help="Git revision from which the submitted notebook was built")
    parser.add_argument("--run-url", help="Version-specific Kaggle run URL to record")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    prepare(args.archive, args.out, args.source_revision, args.run_url)
