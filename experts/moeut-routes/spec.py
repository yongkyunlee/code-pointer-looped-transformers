"""Release pins and shared protocol constants."""

import hashlib
import json
from pathlib import Path

HF_REPO = "robertcsordas/moeut_training_checkpoints"
HF_REV = "552584d4db191b9dfe2f9200f822e178e3cac2ed"
TRAIN_REV = "521093a88007524b7ec9112be78769eb0d7c465f"
RELEASE_REV = "87f04973d3db3ad7cb4ca67a0750241e40210d3c"
C4_REV = "1ddc917116b730e1859edef32896ec5c16be51d0"
C4_FILE = "en/c4-validation.00000-of-00008.json.gz"
C4_SHA = "1f25b6af12da84115301d4ee93ea5246c8fea5bb4a2008472794d95b917cc97f"
TOKEN_FILE = "cache/C4/C4-en-8000/tokenizer.model.model"
TOKEN_SHA = "a2facea64c6a97a9b37c152d37f6caa5581d5b463ed25ec0a75daf5c9dc889ba"
# group width, repeats, published C4 perplexity, SHA-256
MODELS = {
    "44M": (2, 8, 18.30, "c14c46dc3b429bfa77718e09947c5943279debe95e3a17ce0f279caf53040b8e"),
    "244M": (2, 9, 13.24, "8c1b5e09dadec63c03e26eeed36966dc088c94f4d2807b10b8c7aa0fca835638"),
    "1040M": (4, 9, 10.90, "22f6c61865a6dfee3ff65675dedb62d195ad385a9bc18dafb9d453cb80a968ad"),
}
SCALES = ("0.005", "0.01", "0.02")
MODES = ("noop", "set", "weights", "random")
SEED = 1729
WINDOW = 1024
BLOCKS = (int((206453965 // WINDOW) * 0.005) // 64) * 64
TOL = 0.025


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def verified(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Checksum mismatch for {path}")
    return Path(path)


def write_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)
