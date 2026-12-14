"""Verify and stage the released T4 control checkpoints without importing PyTorch."""

import hashlib
import io
import json
from pathlib import Path
import pickletools
import subprocess
from zipfile import ZipFile


T4_SOURCE = "904c5b9ffefbc53ef61d0dcb50d1b427acb20c4c"
T4_RESULTS = "24152c15984e0916fe1e9dfcd2763e0ff448c38a"
T4_PREREG = "27863caae1914529f7dd31c968757ecf7099a3c3"
T4_ZIP_SHA256 = "94dcbbdf18d6408d476c7f7a842037afaa5bf7789df7a7716eff38777afad49e"
T4_INDEX_SHA256 = "11a02b74ebb8b71f4bdb58e9b23741535615dde85560452587c71213e1501cc6"
T4_DIR = "experiments/loop-transformer/tying-dial"
T4_FILENAME = "tying-dial-results.zip"
CONTROL_FILES = ("checkpoint.pt", "fit.json", "completed.json", "predictions.jsonl.gz",
                 "ref.npz", "steps.csv.gz")


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def locate_archive(root=Path("/kaggle/input")):
    """Find the original private notebook output, including versioned Kaggle mounts."""
    candidates = sorted(Path(root).rglob(T4_FILENAME))
    for path in candidates:
        if path.is_file() and file_sha(path) == T4_ZIP_SHA256:
            return path
    raise FileNotFoundError(
        f"Attach yongkyunlee/tying-dial private version 3 output. Expected {T4_FILENAME} "
        f"with SHA-256 {T4_ZIP_SHA256} under {root}. Found {candidates}."
    )


def checkpoint_identity(data):
    # All T4 scalar identifiers precede the tensor state in the saved dictionary.
    # Inspect those literal fields without executing the pickle or loading tensors.
    with ZipFile(io.BytesIO(data)) as checkpoint:
        [member] = [name for name in checkpoint.namelist() if name.endswith("/data.pkl")]
        fields = []
        for op, value, _ in pickletools.genops(checkpoint.read(member)):
            if value == "state":
                require(len(fields) % 2 == 0, "Invalid checkpoint identity")
                return dict(zip(fields[::2], fields[1::2]))
            if op.name in {"BINUNICODE", "BININT1", "BININT2", "BININT", "BINFLOAT", "NONE"}:
                fields.append(value)
    raise ValueError("T4 checkpoint has no state dictionary")


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args])


def verify_sources(z, manifest, repo):
    index_bytes = z.read("source/source-index.json")
    require(hashlib.sha256(index_bytes).hexdigest() == T4_INDEX_SHA256, "Unexpected T4 source index")
    index = json.loads(index_bytes)
    require(index["source_commit"] == manifest["source_commit"] == T4_SOURCE, "Unexpected T4 training source")
    for alias, entry in index["sources"].items():
        name = f"source/{alias}"
        source = z.read(name)
        require(hashlib.sha256(source).hexdigest() == manifest["sha256"][name] == entry["sha256"],
                f"T4 source digest differs for {alias}")
        if repo is not None:
            blob = git(repo, "show", f"{entry['commit']}:{entry['path']}")
            require(blob == source, f"T4 source differs from Git for {alias}")
    if repo is not None:
        prereg = git(repo, "show", f"{T4_PREREG}:{T4_DIR}/PREREGISTRATION.md")
        require(prereg == z.read("source/PREREGISTRATION.md"), "T4 design differs from preregistration")


def verify_controls(archive_path, target=None, repo=None):
    """Return a provenance receipt and optionally extract the 32 verified final fits."""
    archive_path = Path(archive_path)
    require(file_sha(archive_path) == T4_ZIP_SHA256, "Unexpected T4 archive SHA-256")
    if repo is not None:
        expected = git(repo, "rev-parse", f"{T4_RESULTS}:{T4_DIR}/{T4_FILENAME}").strip()
        require(git(repo, "hash-object", str(archive_path.resolve())).strip() == expected,
                "T4 archive differs from the results commit")
        frozen_sum = git(repo, "show", f"{T4_RESULTS}:{T4_DIR}/{T4_FILENAME}.sha256").decode().split()
        require(frozen_sum == [T4_ZIP_SHA256, T4_FILENAME], "T4 published checksum differs")

    checkpoints = {}
    with ZipFile(archive_path) as z:
        manifest = json.loads(z.read("manifest.json"))
        require(json.loads(z.read("runtime.json"))["source_commit"] == T4_SOURCE, "Wrong T4 runtime")
        verify_sources(z, manifest, repo)
        for task, width in (("maze", 48), ("carry", 32)):
            for seed in range(1729, 1737):
                for arm in ("regular", "tied"):
                    prefix = f"fits/{task}/{seed}/{arm}"
                    payload = {name: z.read(f"{prefix}/{name}") for name in CONTROL_FILES}
                    meta = json.loads(payload["fit.json"])
                    seal = json.loads(payload["completed.json"])
                    identity = dict(task=task, seed=seed, recipe=arm, source_commit=T4_SOURCE)
                    require(all(meta[k] == seal[k] == v for k, v in identity.items()),
                            f"Wrong T4 control metadata for {prefix}")
                    architecture = dict(width=width, kind="tied" if arm == "tied" else "untied",
                                        penalty_lambda=None if arm == "tied" else 0.0)
                    require(all(meta[k] == v for k, v in architecture.items()) and meta["native_blocks"] == 8,
                            f"Wrong T4 architecture for {prefix}")
                    require(checkpoint_identity(payload["checkpoint.pt"]) == dict(identity, **architecture, depth=8),
                            f"Wrong embedded checkpoint identity for {prefix}")
                    for name, data in payload.items():
                        digest = hashlib.sha256(data).hexdigest()
                        require(manifest["sha256"][f"{prefix}/{name}"] == digest, f"Wrong hash for {prefix}/{name}")
                        if name != "completed.json":
                            require(seal["sha256"][name] == digest, f"Wrong fit receipt for {prefix}/{name}")
                    require(meta["checkpoint_sha256"] == seal["sha256"]["checkpoint.pt"],
                            f"Wrong checkpoint digest for {prefix}")
                    checkpoints[prefix] = meta["checkpoint_sha256"]
                    if target is not None:
                        dest = Path(target) / prefix
                        dest.mkdir(parents=True, exist_ok=True)
                        for name, data in payload.items():
                            (dest / name).write_bytes(data)

    require(len(set(checkpoints.values())) == 32, "Missing or duplicate T4 final checkpoints")
    return dict(source_commit=T4_SOURCE, results_commit=T4_RESULTS, preregistration_commit=T4_PREREG,
                archive_sha256=T4_ZIP_SHA256, source_index_sha256=T4_INDEX_SHA256, checkpoints=checkpoints)
