"""Fetch only pinned runtime files into the default Hub cache and verify weight digests."""
import hashlib
import json
import sys
import time
from tempfile import NamedTemporaryFile
from requests.exceptions import ConnectionError, Timeout
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

ROOT = Path(__file__).resolve().parent
MODELS = json.loads((ROOT / "models.json").read_text())
PATTERNS = ["*.safetensors", "*.bin", "*.py", "*.json", "*.txt", "*.model", "*.jinja"]

def fetch(key, spec):
    api = HfApi(token=False)
    info = api.model_info(spec["repo"], revision=spec["revision"], files_metadata=True)
    assert info.sha == spec["revision"]
    path = Path(snapshot_download(repo_id=spec["repo"], revision=info.sha, token=False,
                                  allow_patterns=PATTERNS, max_workers=2))
    assets = []
    for entry in info.siblings:
        if not any(Path(entry.rfilename).match(p) for p in PATTERNS):
            continue
        file = path / entry.rfilename
        if file.stat().st_size != entry.size:
            raise ValueError(f"Size mismatch: {file}")
        if entry.lfs:
            with file.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != entry.lfs.sha256:
                    raise ValueError(f"Weight digest mismatch: {file}")
        assets.append(dict(name=entry.rfilename, bytes=entry.size,
                           sha256=entry.lfs.sha256 if entry.lfs else None))
    result = dict(key=key, repository=info.id, revision=info.sha, files=assets)
    receipt = ROOT / "raw" / f"cache-{key}.json"
    with NamedTemporaryFile("w", dir=receipt.parent, prefix=".cache-", delete=False) as pending:
        pending.write(json.dumps(result, indent=2)+"\n")
    Path(pending.name).replace(receipt)
    print("Verified", key, sum(f["bytes"] for f in assets), flush=True)

def retry(key, spec):
    for attempt in range(4):
        try:
            fetch(key, spec)
            return
        except (ConnectionError, Timeout) as exc:
            if attempt == 3: raise
            print(f"Retry {key} after {type(exc).__name__}", flush=True)
            time.sleep(2**attempt)

if __name__ == "__main__":
    (ROOT / "raw").mkdir(exist_ok=True)
    for key in sys.argv[1:] or MODELS:
        retry(key, MODELS[key])
        if "tokenizer" in MODELS[key]:
            retry(key+"-tokenizer", MODELS[key]["tokenizer"])
