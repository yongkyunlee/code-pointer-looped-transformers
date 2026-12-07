"""Compare each looped Llama layer with the regular Llama layer that started from the same parent layer.

Reads FP32 safetensors on CPU, with no forward pass. Downloads the pinned checkpoints on first run.

    python measure.py        # writes results/raw.json
"""
import json
import time
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

HERE = Path(__file__).resolve().parent
PINS = json.loads((HERE / "models.json").read_text())
RESULTS = HERE / "results"
LOOPED = ["llama4", "llama8", "llama16", "llama32"]
TYPES = ["q", "k", "v", "o", "gate", "up", "down"]
# McLeish et al. (4,6,4): looped part -> parent layer index, counting from zero; layers 4 and 5 dropped
SOURCE = {("prelude", i): i for i in range(4)} | {("core_block", i): 6 + i for i in range(6)} | {
    ("coda", i): 12 + i for i in range(4)}


class Weights:
    def __init__(self, name):
        spec = PINS[name]
        snap = Path(snapshot_download(spec["repo"], revision=spec["revision"], allow_patterns=["*.safetensors"]))
        self.files = {}
        for f in sorted(snap.glob("*.safetensors")):
            with safe_open(f, "pt") as h:
                for k in h.keys():
                    self.files[k] = f
        assert self.files, snap

    def get(self, key):
        with safe_open(self.files[key], "pt") as h:
            return h.get_tensor(key).float()


def regular_matrix(w, layer, t):
    p = f"model.layers.{layer}."
    key = {"q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.o_proj",
           "gate": "mlp.gate_proj", "up": "mlp.up_proj", "down": "mlp.down_proj"}[t]
    return w.get(p + key + ".weight")


def looped_matrix(w, part, i, t):
    p = f"transformer.{part}.{i}."
    if t in ("q", "k", "v"):
        q, k, v = w.get(p + "attn.Wqkv.weight").split([2048, 512, 512], dim=0)
        return {"q": q, "k": k, "v": v}[t].contiguous()
    if t == "o":
        return w.get(p + "attn.proj.weight")
    if t == "down":
        return w.get(p + "mlp.proj.weight")
    gate, up = w.get(p + "mlp.fc.weight").chunk(2, dim=0)
    return (gate if t == "gate" else up).contiguous()


def stats(m):
    x = m.flatten().double()
    mean, std = x.mean(), x.std()
    z = (x - mean) / std
    s1 = torch.linalg.matrix_norm(m, ord=2).item()
    fro = torch.linalg.matrix_norm(m).item()
    return {"rms": x.pow(2).mean().sqrt().item(), "sigma1": s1, "stable_rank": fro ** 2 / s1 ** 2,
            "kurtosis": (z.pow(4).mean() - 3).item(), "outlier_share": (z.abs() > 6).double().mean().item(),
            "max_over_std": (x.abs().max() / std).item(), "fro": fro}


def cosine(a, b):
    return torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()


def main():
    t0 = time.time()
    reg = Weights("regular")
    reg_m = {(l, t): regular_matrix(reg, l, t) for l in range(16) for t in TYPES}
    out = {"regular": {f"{l}/{t}": stats(m) for (l, t), m in reg_m.items()},
           "regular_norms": {str(l): {"norm_1": reg.get(f"model.layers.{l}.input_layernorm.weight").mean().item(),
                                       "norm_2": reg.get(f"model.layers.{l}.post_attention_layernorm.weight").mean().item()}
                             for l in range(16)}}
    print(f"regular done {time.time() - t0:.0f}s", flush=True)
    for name in LOOPED:
        w = Weights(name)
        gate, pairs, norms = [], {}, {}
        for (part, i), src in SOURCE.items():
            for t in TYPES:
                m = looped_matrix(w, part, i, t)
                sims = [cosine(m, reg_m[(l, t)]) for l in range(16)]
                best = max(range(16), key=lambda l: sims[l])
                gate.append({"part": part, "i": i, "type": t, "source": src, "best": best,
                             "cos_source": sims[src], "cos_next": sorted(sims)[-2] if best == src else sims[best]})
                s = reg_m[(src, t)]
                pairs[f"{part}.{i}/{t}"] = {"part": part, "i": i, "type": t, "source": src,
                                            "rel_distance": (torch.linalg.matrix_norm(m - s) / torch.linalg.matrix_norm(s)).item(),
                                            "looped": stats(m)}
            norms[f"{part}.{i}"] = {"source": src, "norm_1": w.get(f"transformer.{part}.{i}.norm_1.weight").mean().item(),
                                    "norm_2": w.get(f"transformer.{part}.{i}.norm_2.weight").mean().item()}
        out[name] = {"gate": gate, "pairs": pairs, "norms": norms}
        print(f"{name} done {time.time() - t0:.0f}s, gate failures:",
              [(g["part"], g["i"], g["type"], g["best"]) for g in gate if g["best"] != g["source"]], flush=True)
    out["meta"] = {"pins": {k: PINS[k] for k in LOOPED + ["regular"]}, "seconds": time.time() - t0,
                   "torch": torch.__version__}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "raw.json").write_text(json.dumps(out, indent=1))
    print("wrote results/raw.json")


if __name__ == "__main__":
    main()
