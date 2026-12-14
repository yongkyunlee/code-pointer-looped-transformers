"""One stage and checkpoint per offline MPS process."""
import argparse
from contextlib import contextmanager
from dataclasses import replace
from importlib.metadata import version
import hashlib
import math
import os
import platform
import resource
import subprocess
import sys
import time
from unittest.mock import patch

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from common import ALPHAS, ARMS, GROWTH, SWAP, BANK, RAW, PINS, ROOT, PROTOCOL, archived_screen, model_for, read, save


@contextmanager
def treatment(adapter, arm):
    original = adapter.step
    def step(h, c, depth):
        if arm == "llama4-cut" and depth > 8:
            c = replace(c, emb=torch.zeros_like(c.emb))
        elif ALPHAS.get(arm, 0):
            h = h + ALPHAS[arm] * c.emb
        return original(h, c, depth)
    with patch.object(adapter, "step", step):
        yield


def growth_gate(ad):
    from measure import gate, gate_pass
    rows = gate(ad)
    for row in rows:
        c = ad.context([row["ids"]])
        h = c.initial
        for d in range(1, ad.native_depth + 1):
            h = ad.step(h, c, d)
        a, b = ad.logits(h, c, (slice(None), -1)), ad.native(c)
        row["finite_logits"] = bool(torch.isfinite(a).all() & torch.isfinite(b).all())
    return dict(passed=gate_pass(rows) and all(r["finite_logits"] for r in rows), probes=rows)


def depth_gate(ad):
    seq = ad.ids("The red box holds a pear. It holds a")
    c = ad.context([seq])
    h = c.emb
    rows = []
    for d in range(1, 6):
        h = ad.step(h, c, d)
        if d not in (1, 4, 5):
            continue
        with patch.object(ad.stack, "total_ut_steps", d):
            ref = ad.m(c.ids, exit_at_step=d-1, logits_to_keep=1, use_cache=False).logits[:, -1].float()
        actual = ad.read(h, c)
        diff = (actual - ref).abs()
        rows.append(dict(depth=d, finite=bool((torch.isfinite(actual) & torch.isfinite(ref)).all()),
                         reference_top=ref.argmax().item(), manual_top=actual.argmax().item(),
                         max_error=diff.max().item(), outside=int((diff > .002 + .001 * ref.abs()).sum())))
    return rows


def swap_gate(ad, out):
    from gates import parity, screen_wipes
    p = parity(ad)
    result = dict(passed=False, parity=p)
    if not (p["native_pass"] and p.get("controls_pass")):
        return result
    if ad.name == "ouro":
        rows = result["depth_parity"] = depth_gate(ad)
        if not all(r["finite"] and r["outside"] == 0 and r["manual_top"] == r["reference_top"] for r in rows):
            return result
    screen_wipes(ad, out, 24)
    measured, original = read(out / "p2-screen.json"), archived_screen(ad.name)
    def donors(screen):
        return {r["id"]: r.get("donor") for r in screen["tested"] if r["id"] in screen["selected"]}
    result.update(selected=len(measured["selected"]), tested=len(measured["tested"]),
                  same_ids=measured["selected"] == original["selected"], same_donors=donors(measured) == donors(original))
    result["passed"] = result["selected"] == 300 and result["same_ids"] and result["same_donors"]
    return result


def growth_panel(ad, out):
    from measure import growth
    seqs = [ad.encode(p["text"]) for p in BANK]
    order = sorted(range(len(BANK)), key=lambda i: len(seqs[i]))
    save(out / "growth-tokens.json", {p["id"]: s for p, s in zip(BANK, seqs, strict=True)})
    for start in range(0, 100, 10):
        path = out / "growth" / f"{start:03}.json"
        if path.exists():
            continue
        rows = growth(ad, BANK, seqs, order[start:start+10], 64, False)
        for r in rows:
            for d, v in enumerate(r["distances"], 1):
                if not math.isfinite(v):
                    raise FloatingPointError(f"Nonfinite growth on {r['id']} at {d}")
        save(path, rows)
        print(ad.name, "growth", start+10, flush=True)


def run(stage, model):
    growth_path = stage in ("growth-gate", "growth")
    sys.path.insert(0, str(GROWTH if growth_path else SWAP))
    from adapter import Adapter
    gates = RAW / model
    gates.mkdir(parents=True, exist_ok=True)
    if not stage.endswith("-gate"):
        if not all(read(gates / f"{s}-gate.json")["passed"] for s in ("growth", "swap")):
            print(model, "stopped at baseline gate")
            return
    assert torch.backends.mps.is_available()
    assert subprocess.check_output(["git", "show", f"{PROTOCOL}:experiments/loop-transformer/reread-intervention/PREREGISTRATION.md"]) == (ROOT / "PREREGISTRATION.md").read_bytes()
    torch.set_num_threads(4)
    start = time.monotonic()
    ad = Adapter(model)
    torch.mps.synchronize()
    torch.mps.empty_cache()
    receipt = dict(stage=stage, model=model, pin=PINS[model], preregistration=PROTOCOL,
                   source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/"worker.py", ROOT/"common.py", *([ROOT/"behavior.py"] if stage == "behavior" else [])]},
                   python=platform.python_version(), packages={n: version(n) for n in ("torch", "transformers", "numpy")},
                   chip=subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
                   memory_bytes=int(subprocess.check_output(["sysctl", "-n", "hw.memsize"])), device="mps",
                   dtype=str(next(ad.m.parameters()).dtype), start_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    assert receipt["chip"] == "Apple M6" and receipt["memory_bytes"] == 32 * 2**30
    with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
        if stage.endswith("-gate"):
            try:
                result = growth_gate(ad) if growth_path else swap_gate(ad, gates)
            except FloatingPointError as e:
                result = dict(passed=False, reason=str(e), evidence=getattr(e, "evidence", None))
            save(gates / f"{stage}.json", result)
            print(model, stage, result, flush=True)
        else:
            for arm in ARMS:
                if model_for(arm) != model:
                    continue
                out = RAW / arm
                out.mkdir(exist_ok=True)
                if (out / "stop.json").exists():
                    continue
                with treatment(ad, arm):
                    try:
                        if stage == "growth":
                            growth_panel(ad, out)
                        else:
                            from behavior import measure
                            measure(ad, out)
                    except FloatingPointError as e:
                        save(out / "stop.json", dict(stage=stage, reason=str(e), evidence=getattr(e, "evidence", None)))
    torch.mps.synchronize()
    receipt.update(seconds=time.monotonic()-start, peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    save(gates / f"{stage}-receipt.json", receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["growth-gate", "swap-gate", "growth", "behavior"])
    parser.add_argument("model", choices=["ouro", "llama4"])
    args = parser.parse_args()
    run(args.stage, args.model)

