"""Verify a downloaded Kaggle result ZIP and recompute estimates without model inference.

python audit.py maze-mechanism-results.zip --output summary.json
For a new recipe, add --input other-checkpoints.zip. Supply --notebook if the
executed notebook contains different source. Requires Python 3 and NumPy.
"""
import argparse
import ast
import base64
from collections import deque
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
import zipfile

import numpy as np

import cone_audit
import probes_audit

HERE = Path(__file__).resolve().parent
ORIGINAL = "04b974b19cf7bec718e9e3461be89dea954f61598d730b0a6811a93ec8b618e3"
ORIGINAL_COMMIT = "86c5ed505fbb68e2d1b398d84820d62964128f46"
INPUT = HERE.parent / "maze/evidence/maze-results.zip"
NOTEBOOK = HERE / "maze-mechanism.ipynb"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def hash_stream(f):
    h = hashlib.sha256()
    for chunk in iter(lambda: f.read(1024 * 1024), b""):
        h.update(chunk)
    return h.hexdigest()


def file_hash(path):
    with Path(path).open("rb") as f:
        return hash_stream(f)


def notebook_payload(path):
    """Read the build_notebook.py payload as a literal without running a notebook cell."""
    payloads = []
    for cell in json.loads(Path(path).read_text())["cells"]:
        if cell["cell_type"] != "code":
            continue
        for node in ast.walk(ast.parse("".join(cell["source"]))):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "b64decode" and len(node.args) == 1
                    and isinstance(node.args[0], ast.Constant)):
                payloads.append(node.args[0].value)
    check(len(payloads) == 1, "Expected one embedded notebook source payload")
    content = json.loads(gzip.decompress(base64.b64decode(payloads[0], validate=True)))
    check(all(PurePosixPath(n).name == n and n not in ("", ".", "..") for n in content),
          "Unsafe filename in notebook")
    return {k: v.encode() for k, v in content.items()}


def members(z):
    names = set()
    for item in z.infolist():
        name = item.filename.removesuffix("/")
        path = PurePosixPath(name)
        check(not path.is_absolute() and not set(path.parts) & {"..", "."}
              and "/" + str(path) == "/" + name and "\\" not in name and "\0" not in name,
              "Unsafe archive member")
        check(name not in names, "Duplicate archive member")
        names.add(name)
    return {i.filename for i in z.infolist() if not i.is_dir()}


def archive_sources(z, manifest, payload, names):
    check(set(manifest["source"]) == set(payload), "Manifest/notebook source set mismatch")
    check({n for n in names if n.startswith("source/")} == {"source/" + n for n in payload},
          "Archived source set mismatch")
    for name, data in payload.items():
        check(z.read("source/" + name) == data, f"Executed source differs from notebook: {name}")
        check(hashlib.sha256(data).hexdigest() == manifest["source"][name], f"Bad source hash: {name}")


def checkpoint_rows(source, manifest, input_sha):
    original = input_sha == ORIGINAL
    check(input_sha == manifest["checkpoint_zip_sha256"], "Checkpoint archive SHA mismatch")
    seeds = manifest["seeds"]
    check(seeds and sorted(set(seeds)) == seeds and all(type(s) is int for s in seeds),
          "Unexpected seed list")
    if original:
        check(seeds == [1729, 1730, 1731], "Original archive needs the three registered seeds")
    check(len(manifest["gpus"]) == 2 and all("T4" in g for g in manifest["gpus"]), "Expected two T4s")
    jobs, streams, recipes = {}, {}, {}
    for r in manifest["checkpoints"]:
        seed, kind, member = r["seed"], r["kind"], r["member"]
        check(seed in seeds and kind in ("tied", "untied"), "Unregistered job")
        check((seed, kind) not in jobs, "Duplicate job")
        check(re.fullmatch("[0-9a-f]{40}", r["commit"]), "Invalid checkpoint source revision")
        if original:
            check(member == f"fits/{seed}-{kind}.pt" and r["commit"] == ORIGINAL_COMMIT,
                  "Unexpected original checkpoint or revision")
        with source.open(member) as f:
            check(hash_stream(f) == r["sha256"], f"Checkpoint bytes differ: {member}")
        meta = json.loads(source.read(str(PurePosixPath(member).with_suffix(".json"))))
        check((int(meta.get("seed", seed)), meta.get("kind", kind)) == (seed, kind),
              f"Sidecar seed/architecture differs: {member}")
        check(meta.get("recipe", kind) == r["recipe"], f"Recipe differs: {member}")
        check(meta.get("checkpoint_sha256", r["sha256"]) == r["sha256"], "Sidecar hash differs")
        if "source_commit" in meta:
            check(meta["source_commit"] == r["commit"], "Sidecar revision differs")
        if original:
            ref = json.loads(source.read(f"test/{seed}-{kind}/metrics.json"))
            check(ref["checkpoint_sha256"] == r["sha256"], "Historical evaluation used different weights")
        check(re.fullmatch("[0-9a-f]{64}", r["stream_hash"])
              and r["stream_hash"] == meta["stream_hash"], "Invalid training stream hash")
        streams[seed, kind] = (meta["stream_hash"], meta.get("label_stream_hash"))
        recipes.setdefault(kind, set()).add(r["recipe"])
        jobs[seed, kind] = r
    expected = {(s, k) for s in seeds for k in ("tied", "untied")}
    check(set(jobs) == expected, "Missing checkpoint or seed pair")
    check(all(len(v) == 1 for v in recipes.values()), "Recipes differ across seeds")
    for seed in seeds:
        check(streams[seed, "tied"] == streams[seed, "untied"], f"Unpaired training streams: {seed}")
    return jobs


def prior_archive(z):
    """Archived masks are raw predictions. Legacy transfer scores are saved matrix entries."""
    frames, transfer = [], {}
    for seed in (1729, 1730, 1731):
        for kind in ("tied", "untied"):
            row = json.loads(z.read(f"test/{seed}-{kind}/mechanisms.json"))
            d = row["depths"]
            transfer[f"{seed}-{kind}"] = {
                target: [row[key][d.index(i)][d.index(8)] for i in (2, 8)]
                for target, key in (("moving", "frontier_transfer"), ("fixed4", "within_four_transfer"))}
            if seed != 1729:
                continue
            grid = np.asarray(row["frame_grid"])
            check(row["frame_index"] == 0 and grid.shape == (17, 17), "Wrong prior frame board")
            if kind == "tied":
                reference_grid = grid
            check(np.array_equal(grid, reference_grid), "Old frame grids differ")
            sy, sx = np.argwhere(grid == 2)[0]
            distance = np.full(grid.shape, -1, int)
            distance[sy, sx] = 0
            queue = deque([(sy, sx)])
            while queue:
                y, x = queue.popleft()
                for j, i in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                    if 0 <= j < 17 and 0 <= i < 17 and grid[j, i] and distance[j, i] < 0:
                        distance[j, i] = distance[y, x] + 1
                        queue.append((j, i))
            for depth in (2, 4, 6, 8):
                gold = (grid == 1) & (distance >= 0) & (distance <= depth)
                pred = (grid == 1) & np.asarray(row["frontier_frames"][d.index(depth)], bool)
                frames.append(dict(seed=seed, kind=kind, board=0, blocks=depth, target=int(gold.sum()),
                                   missed=int((gold & ~pred).sum()), extra=int((~gold & pred).sum())))
    return dict(frames=frames, saved_m2_2to8_and_8to8=transfer)


def fixture_generator(payload):
    # Import only the trusted local generator, after checking its exact executed bytes.
    p = HERE.parent / "maze/data.py"
    check(p.read_bytes() == payload["data.py"], "Local fixture generator differs from the notebook")
    spec = importlib.util.spec_from_file_location("pinned_maze_fixtures", p)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_fixtures(root, jobs, gen):
    probes = [gen.make_maze(17, "mechanism-probe-test-v1", i) for i in range(64)]
    grids = np.stack([m.grid for m in probes])
    dist = np.stack([m.distance for m in probes])
    cone = [gen.make_wall_drop(17, "mechanism-cone-v1", i) for i in range(64)]
    stop = [gen.make_maze(17, "mechanism-stop-v1", i) for i in range(128)]
    grid_id = lambda grid: hashlib.sha256(grid.astype("u1").tobytes()).hexdigest()
    cone_fixtures = [(grid_id(open_maze.grid), list(site)) for open_maze, _, site in cone]
    stop_fixtures = [(grid_id(m.grid), int(m.distance[m.goal])) for m in stop]
    for seed, kind in jobs:
        folder = root / f"{seed}-{kind}"
        with np.load(folder / "probes.npz", allow_pickle=False) as a:
            check((int(a["seed"]), str(a["kind"])) == (seed, kind), "Probe rows in wrong job")
            check(np.array_equal(a["grid"], grids) and np.array_equal(a["distance"], dist),
                  "Probe grid/BFS mismatch")
            expected_blocks = 2 if kind == "tied" else 8
            check(a["m3"].shape[2] == expected_blocks, "Missing or unexpected physical block")
        for task, refs in (("cone", cone_fixtures), ("stop", stop_fixtures)):
            with (folder / f"{task}.jsonl").open() as f:
                for line in f:
                    r = json.loads(line)
                    check((r["seed"], r["kind"], r["split"]) == (seed, kind, f"mechanism-{task}-v1"),
                          "M4/M6 rows in wrong job or split")
                    ref = (r["grid"], r["source" if task == "cone" else "path_edges"])
                    check(0 <= r["board"] < len(refs) and ref == refs[r["board"]], "Fixture mismatch")


def audit(results, input_path, notebook):
    input_sha = file_hash(input_path)
    payload = notebook_payload(notebook)
    with zipfile.ZipFile(results) as run, zipfile.ZipFile(input_path) as checkpoints:
        names = members(run)
        members(checkpoints)
        manifest = json.loads(run.read("manifest.json"))
        archive_sources(run, manifest, payload, names)
        jobs = checkpoint_rows(checkpoints, manifest, input_sha)
        raw = {f"{seed}-{kind}/{f}" for seed, kind in jobs
               for f in ("probes.npz", "cone.jsonl", "stop.jsonl")}
        check(names == raw | {"manifest.json"} | {"source/" + n for n in payload},
              "Unexpected/incomplete set of raw files")
        summary = dict(result_archive_sha256=file_hash(results), manifest=manifest)
        if input_sha == ORIGINAL:
            summary["prior_archive"] = prior_archive(checkpoints)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Copy only these validated filenames and never replay archived executable files.
            for name in sorted(raw):
                target = root / name
                target.parent.mkdir(exist_ok=True)
                with run.open(name) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
            verify_fixtures(root, jobs, fixture_generator(payload))
            summary["probes"] = probes_audit.summarize(root)
            summary["cone_stop"] = cone_audit.summarize(root)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--notebook", type=Path, default=NOTEBOOK)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    summary = audit(args.results, args.input, args.notebook)
    if args.output:
        args.output.write_text(json.dumps(summary, allow_nan=False, indent=2) + "\n")
    count = len(summary["manifest"]["checkpoints"])
    print(f"Verified {count} jobs; result archive SHA-256 {summary['result_archive_sha256']}")
    if args.output:
        print(args.output)
