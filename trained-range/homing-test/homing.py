"""M12 homing test. One model per process: python homing.py {gate,measure} MODEL [--batch N]."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import platform
import resource
import subprocess
import threading
import time
from pathlib import Path

import torch
from adapter import Adapter
from gates import PROMPTS, buckets, candidate, parity, save, score
from prepare import BASE, PINS, digest

RAW = BASE / "raw"
PREREG = "3dad866f"
WIPE, END = 8, 64
TS = (0.0, 0.25, 0.5, 0.75, 1.0)


def receipt_base(ad, stage):
    return dict(model=ad.name, pin=PINS[ad.name], stage=stage, dtype=str(ad.dtype), prereg=PREREG,
                python=platform.python_version(), versions={k: version(k) for k in ("torch", "transformers", "tokenizers", "numpy")},
                chip=subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
                source_sha256={p: sha256((BASE / p).read_bytes()).hexdigest() for p in ("homing.py", "adapter.py", "gates.py", "prepare.py")},
                start_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))


def panel(ad, batch, out):
    rows = [candidate(ad, p["id"], p["text"], p["answer"], p["seed"]) for p in PROMPTS]
    depths = {ad.depth} if ad.name == "regular" else {ad.depth, WIPE}
    score(ad, rows, depths, batch)
    family = {p["id"]: p["family"] for p in PROMPTS}
    usable = [r for r in rows if all(r["top"][str(d)] == r["gold"] for d in depths)]
    selected = []
    for r in usable:
        peers = [q for q in usable if family[q["id"]] == family[r["id"]] and len(q["ids"]) == len(r["ids"]) and q["gold"] != r["gold"]]
        if peers:
            d = min(peers, key=lambda q: digest("homing/" + r["id"] + "/" + q["id"]))
            selected.append(dict(id=r["id"], ids=r["ids"], gold=r["gold"], seed=r["seed"], family=family[r["id"]],
                                 donor=d["id"], donor_ids=d["ids"], donor_gold=d["gold"], donor_seed=d["seed"]))
        if len(selected) == 300:
            break
    save(out / "panel.json", dict(screened=len(rows), usable=len(usable), selected=selected))
    return selected


def readout(ad, h, c, own, donor):
    p = ad.read(h, c).float().softmax(-1)
    if not torch.isfinite(p).all():
        raise FloatingPointError("nonfinite readout")
    idx = torch.arange(p.shape[0], device=p.device)
    return p[idx, own].tolist(), p[idx, donor].tolist(), p.argmax(-1).tolist()


def run_batch(ad, part, end, check=False):
    """Returns per-recipient records. Recurrent models are read at every loop; the regular model only at the end."""
    loop = ad.name != "regular"
    c = ad.context([r["ids"] for r in part])
    dc = ad.context([r["donor_ids"] for r in part])
    own = torch.tensor([r["gold"] for r in part], device="mps")
    don = torch.tensor([r["donor_gold"] for r in part], device="mps")
    h = ad.initial(c, [r["seed"] for r in part])
    hd = ad.initial(dc, [r["donor_seed"] for r in part])
    pre = []
    for d in range(1, WIPE + 1):
        h = ad.step(h, c, d)
        hd = ad.step(hd, dc, d)
        if loop:
            pre.append(readout(ad, h, c, own, don))
    out = {}
    for t in TS:
        x = h.clone() if t == 0 else ((1 - t) * h.float() + t * hd.float()).to(h.dtype)
        traj = []
        for d in range(WIPE + 1, end + 1):
            x = ad.step(x, c, d)
            if loop or d == end:
                traj.append(readout(ad, x, c, own, don))
        out[t] = traj
    if check:
        # Gate 2: an uninterrupted clean run must equal the t = 0 branch exactly.
        y = ad.initial(c, [r["seed"] for r in part])
        ref = []
        for d in range(1, end + 1):
            y = ad.step(y, c, d)
            if d > WIPE and (loop or d == end):
                ref.append(readout(ad, y, c, own, don))
        if ref != out[0.0]:
            raise AssertionError("t = 0 branch differs from the uninterrupted clean run")
    recs = []
    for i, r in enumerate(part):
        rec = dict(id=r["id"], family=r["family"], donor=r["donor"],
                   pre=[[a[0][i], a[1][i], a[2][i]] for a in pre],
                   post={str(t): [[a[0][i], a[1][i], a[2][i]] for a in tr] for t, tr in out.items()})
        recs.append(rec)
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["gate", "measure"])
    ap.add_argument("model")
    ap.add_argument("--batch", type=int, default=24)
    a = ap.parse_args()
    torch.set_num_threads(4)
    out = RAW / a.model
    out.mkdir(parents=True, exist_ok=True)
    ad = Adapter(a.model)
    end = ad.depth if a.model == "regular" else END
    rec = receipt_base(ad, a.stage)
    start, peak, stop = time.monotonic(), [0], threading.Event()

    def sample():
        while not stop.wait(.2):
            peak[0] = max(peak[0], torch.mps.driver_allocated_memory())
    threading.Thread(target=sample, daemon=True).start()
    try:
        with torch.inference_mode(), ad.math(), ad.precision():
            if a.stage == "gate":
                p = parity(ad)
                rec["parity"] = p
                ok = p["native_pass"] and p.get("controls_pass", False)
                if ok:
                    sel = panel(ad, a.batch, out)
                    rec["recipients"] = len(sel)
                    ok = len(sel) >= 100
                    if ok:
                        first = next(buckets(sel, a.batch))
                        run_batch(ad, first, end, check=True)
                        rec["t0_exact"] = True
                rec["passed"] = ok
                print(a.model, "gate", ok, rec.get("recipients"), p.get("max_error"), flush=True)
            else:
                g = json.loads((out / "gate-receipt.json").read_text())
                assert g["passed"], "gate failed"
                sel = json.loads((out / "panel.json").read_text())["selected"]
                for n, part in enumerate(buckets(sel, a.batch)):
                    dest = out / f"shard-{len(part[0]['ids']):02d}-{part[0]['id']}.json"
                    if dest.exists():
                        continue
                    save(dest, run_batch(ad, part, end))
                    print(a.model, "shard", n, dest.name, f"{time.monotonic()-start:.0f}s", flush=True)
        torch.mps.synchronize()
        rec["completed"] = True
    finally:
        stop.set()
        rec.update(seconds=time.monotonic() - start, peak_driver_bytes=peak[0], peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        save(out / f"{a.stage}-receipt.json", rec)


if __name__ == "__main__":
    main()
