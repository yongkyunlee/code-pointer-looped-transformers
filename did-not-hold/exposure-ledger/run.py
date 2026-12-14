"""Run the eligibility checks before admitting any model to the noise sweep."""
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
import argparse
import base64
from contextlib import nullcontext
import gc
import gzip
import json
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time

import numpy as np
import torch
import transformers
from torch.nn.attention import SDPBackend, sdpa_kernel

from intervene import TYPES, SMALL, LEVELS, SEEDS, Damage
from setup_inputs import MODELS, sha, write
from panels import Digits, Boards


def fits():
    yield "llama4", True, 0
    yield "regular", False, 0
    for key, seeds in [("maze", range(1729, 1737)), ("life", [17, 29, 43, 71])]:
        for seed in seeds:
            for tied in (True, False):
                yield key, tied, seed


def groups(tied):
    return ("shared", "first") if tied else ("one", "six")


def name(key, tied, seed):
    return key if key in MODELS else f"{key}-{seed}-{'tied' if tied else 'regular'}"


def pack(a, digits):
    a = np.asarray(a, dtype=np.uint8)
    return base64.b64encode(a.tobytes() if digits else np.packbits(a).tobytes()).decode()


def memory():
    return dict(peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                driver_bytes=torch.mps.driver_allocated_memory())


def gate(panel, raw, fit):
    start = time.monotonic()
    digits = panel.key in MODELS
    preds, scores = panel.predictions()
    ref = panel.reference
    parity = panel.pilot(scores)
    agreement = float((preds == ref).mean())
    pilot_ok = all(np.isfinite(r["gap"]) and r["gap"] <= .05 for r in parity) if digits else parity and agreement >= .98
    controls = {}
    for group in groups(panel.tied):
        damage = Damage(panel, "q", group, SEEDS[0])
        originals = [module.weight for module, *_ in damage.layers]
        with damage.apply(.3) as (errors, counter):
            panel.unit()
        expected = {"shared": panel.visits, "first": 1, "six": 6, "one": 1}[group]
        controls[group] = dict(**counter, expected_uses=expected, norms=errors,
                               restored=all(module.weight is saved for (module, *_), saved in zip(damage.layers, originals)))
        assert counter["calls"] == max(expected, panel.visits) and counter["uses"] == expected
        assert controls[group]["restored"] and all(abs(e - .3) < .0002 for e in errors)
    receipt = dict(fit=fit, key=panel.key, tied=panel.tied, visits=panel.visits,
                   passed=bool(pilot_ok), native=parity, archive_agreement=agreement,
                   shape=list(preds.shape), gold=pack(panel.gold, digits), clean=pack(preds, digits),
                   reference=pack(ref, digits), groups=controls, elapsed_s=time.monotonic()-start, **memory())
    if digits:
        receipt.update(repo=MODELS[panel.key][0], revision=MODELS[panel.key][1],
                       digit_logits=scores.tolist(), corpus_sha256=sha((raw/"corpus.jsonl").read_bytes()))
    else:
        receipt.update(checkpoint_sha256=panel.checkpoint, fixture_sha256=panel.input_hash)
    write(raw / ("gate-"+fit+".json"), receipt)
    print("gate", fit, "pass" if pilot_ok else "FAIL", f"archive agreement {agreement:.4f}", flush=True)
    return bool(pilot_ok)


def sweep(panel, raw, fit):
    digits = panel.key in MODELS
    gate_result = json.loads((raw / ("gate-"+fit+".json")).read_text())
    assert gate_result["passed"]
    clean, _ = panel.predictions()
    assert pack(clean, digits) == gate_result["clean"], "Reloaded predictions differ from gate"
    for matrix in TYPES if digits else SMALL:
        for group in groups(panel.tied):
            path = raw / f"rows-{fit}-{matrix}-{group}.jsonl.gz"
            if path.exists():
                continue
            started = time.monotonic()
            tmp = path.with_suffix(".part")
            with gzip.open(tmp, "wt", compresslevel=3) as f:
                for seed in (*SEEDS, 0):
                    damage = Damage(panel, matrix, group, seed)
                    for fraction in LEVELS if seed else [1.]:
                        tick = time.monotonic()
                        with damage.apply(fraction) as (errors, counts):
                            pred, _ = panel.predictions()
                        uses = {"shared": panel.visits, "first": 1, "six": 6, "one": 1}[group]
                        assert counts == dict(calls=max(panel.visits, uses)*panel.batch_count, uses=uses*panel.batch_count)
                        row = dict(fit=fit, key=panel.key, group=group, matrix=matrix, seed=seed,
                                   fraction=fraction if seed else None, uses=uses, norms=errors,
                                   pred=pack(pred, digits), elapsed_s=time.monotonic()-tick, **memory())
                        f.write(json.dumps(row, allow_nan=False) + "\n")
                del damage
            tmp.replace(path)
            print("measured", fit, matrix, group, "31 conditions", round(time.monotonic()-started, 1), "s", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["gate", "sweep"])
    p.add_argument("raw", type=Path)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--fit")
    args = p.parse_args()
    raw = args.raw.resolve()
    sys.path.insert(0, str(raw / "source"))
    from attention import fp32_attention
    torch.set_num_threads(4)
    assert torch.backends.mps.is_available() and (raw/"inputs.json").is_file()
    git = lambda *args: subprocess.check_output(["git", *args], cwd=Path(__file__).parent, text=True).strip()
    env = dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
               transformers=transformers.__version__, hardware=torch.backends.mps.get_name(),
               platform=platform.platform(), batch=args.batch, prereg=git("log","-1","--format=%H","--","PREREGISTRATION.md"),
               runner_sha256={p.name:sha(p.read_bytes()) for p in Path(__file__).parent.glob("*.py")})
    if args.phase == "sweep":
        for spec in fits():
            assert json.loads((raw/("gate-"+name(*spec)+".json")).read_text())["passed"]
    write(raw/(args.phase+"-env.json"), env)
    for key, tied, seed in fits():
        fit = name(key, tied, seed)
        if args.fit and fit != args.fit:
            continue
        with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH), fp32_attention() if key == "llama4" else nullcontext():
            panel = Digits(key, raw, args.batch) if key in MODELS else Boards(key, tied, seed, raw)
            if args.phase == "gate":
                if not gate(panel, raw, fit):
                    return 2
            else:
                sweep(panel, raw, fit)
            del panel
        gc.collect()
        torch.mps.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())
