"""Reload all nine saved LoRAs and repeat one original six-hop evaluation batch."""
import gc
import json

from safetensors.torch import load_file
from worker import Adapter, SCHEDULE, _model, attach, inputs, sdpa_kernel, SDPBackend, sweep, torch
from data import DEPTHS, MODELS, RAW, ROOT, SEEDS, dump, load_rows, sha


def main():
    rows = [r for r in load_rows("test") if r["hops"] == 6][:8]
    verified = {}
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        for name in MODELS:
            model = _model(SCHEDULE[name], "mps", torch.float32)
            attach(model, name == "regular", SEEDS[0])
            target = {n:p for n,p in model.named_parameters() if p.requires_grad}
            ad = Adapter(SCHEDULE[name],model,None,"mps")
            for seed in SEEDS:
                tag=f"trained-{name}-{seed}"
                metadata = json.loads((RAW/f"{tag}.json").read_text())["training"]
                path = ROOT / "adapters" / metadata["adapter_file"]
                digest = sha(path)
                assert digest == metadata["adapter_sha256"]
                saved=load_file(str(path))
                assert set(saved)==set(target)
                for n,p in target.items():
                    p.copy_(saved[n])
                ids,state = inputs(ad,rows)
                by_depth = [x.argmax(-1).tolist() for _,x in sweep(ad,ids,state,DEPTHS)]
                actual=[list(x) for x in zip(*by_depth)]
                reference = {r["id"]:r["top"] for r in load_rows(tag+"-predictions")}
                assert actual==[reference[r["id"]] for r in rows]
                verified[tag]=dict(adapter_sha256=digest,top=actual)
                print(tag, "48/48 top IDs match",flush=True)
            del ids, state, target, p, ad, model
            gc.collect()
            torch.mps.empty_cache()
    dump(RAW/"adapter-replay.json",dict(ids=[r["id"] for r in rows],depths=DEPTHS,adapters=verified))


if __name__=="__main__":
    main()
