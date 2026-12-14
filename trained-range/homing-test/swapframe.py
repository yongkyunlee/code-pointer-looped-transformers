"""Display-only frame added after the main run (not preregistered): the readout of the mixed state at loop 8,
before any further loop. Usage: python swapframe.py MODEL [--batch N]."""
import argparse
import json
import torch
from adapter import Adapter
from gates import buckets, save
from homing import RAW, TS, WIPE, readout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--batch", type=int, default=24)
    a = ap.parse_args()
    torch.set_num_threads(4)
    ad = Adapter(a.model)
    sel = json.loads((RAW / a.model / "panel.json").read_text())["selected"]
    out = {}
    with torch.inference_mode(), ad.math(), ad.precision():
        for part in buckets(sel, a.batch):
            c = ad.context([r["ids"] for r in part])
            dc = ad.context([r["donor_ids"] for r in part])
            own = torch.tensor([r["gold"] for r in part], device="mps")
            don = torch.tensor([r["donor_gold"] for r in part], device="mps")
            h = ad.initial(c, [r["seed"] for r in part])
            hd = ad.initial(dc, [r["donor_seed"] for r in part])
            for d in range(1, WIPE + 1):
                h, hd = ad.step(h, c, d), ad.step(hd, dc, d)
            for t in TS:
                x = h.clone() if t == 0 else ((1 - t) * h.float() + t * hd.float()).to(h.dtype)
                po, pd, top = readout(ad, x, c, own, don)
                for i, r in enumerate(part):
                    out.setdefault(r["id"], {})[str(t)] = [po[i], pd[i], top[i]]
    save(RAW / a.model / "swapframe.json", out)
    print(a.model, "swap frame", len(out), flush=True)


if __name__ == "__main__":
    main()
