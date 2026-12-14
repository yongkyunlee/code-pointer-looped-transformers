"""Recompute the numerical gate from saved, full-vocabulary next-token logits."""
import json
from pathlib import Path

import numpy as np

LIMITS = {"native16": (0.025, 0.005), "native32": (0.08, 0.03)}
PROBES = ("The capital of France is", 'Write one JSON call on one line with the name "echo" and the integer argument n=5.')


def compare(actual, reference, mode):
    if actual.shape != (166144,) or reference.shape != actual.shape:
        raise ValueError("Incomplete vocabulary")
    if not (np.isfinite(actual).all() and np.isfinite(reference).all()):
        return {"passed": False, "reason": "nonfinite logits"}
    a = actual.astype(np.float64)
    b = reference.astype(np.float64)
    ac = a - a.mean()
    bc = b - b.mean()
    relative_rms = float(np.linalg.norm(ac - bc) / np.linalg.norm(bc))
    logp = b - np.logaddexp.reduce(b)
    logq = a - np.logaddexp.reduce(a)
    kl = float(np.sum(np.exp(logp) * (logp - logq)))
    rms_max, kl_max = LIMITS[mode]
    return dict(relative_rms=relative_rms, kl=kl, max_abs=float(np.max(np.abs(a-b))),
                reference_top1=int(b.argmax()), actual_top1=int(a.argmax()),
                passed=(relative_rms <= rms_max and kl <= kl_max))


def summary(path):
    checks = {}
    expected = set()
    with np.load(path, allow_pickle=False) as vectors:
        for i in range(len(PROBES)):
            for depth in range(1, 5):
                for phase in ("prefill", "decode"):
                    key = f"p{i}_d{depth}_{phase}"
                    actual = vectors[key + "_actual"]
                    expected.add(key + "_actual")
                    for mode in (("native16", "native32") if depth == 2 else ("native16",)):
                        refkey = key + "_" + mode
                        checks[refkey] = compare(actual, vectors[refkey], mode)
                        expected.add(refkey)
        if set(vectors.files) != expected:
            raise ValueError("Logit archive has unexpected members")
    return checks


def audit_reference(directory):
    directory = Path(directory)
    report = json.loads((directory / "reference.json").read_text())
    recomputed = summary(directory / "reference-logits.npz")
    if not report["passed"] or not all(c["passed"] for c in recomputed.values()):
        raise ValueError("Reference gate failed")
    if set(report["checks"]) != set(recomputed):
        raise ValueError("Incomplete reference report")
    for key, metrics in recomputed.items():
        for name, value in metrics.items():
            if not np.isclose(value, report["checks"][key][name], rtol=1e-8, atol=1e-10):
                raise ValueError(f"Reference mismatch at {key}.{name}")
    for depth in range(1, 5):
        for phase in ("prefill", "decode"):
            key = f"d{depth}_{phase}"
            if report["block_trace"][key] != list(range(22)) * depth:
                raise ValueError(f"Unexpected block traversal at {key}")
    return report
