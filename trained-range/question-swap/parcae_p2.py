"""Run Parcae's independent P2 eligibility gate after a confirmed P1 numerical failure."""
import json
import torch
from unittest.mock import patch
from gates import save,screen_wipes

def run(ad,out,batch):
    try:
        screen_wipes(ad,out,batch)
    except FloatingPointError as exc:
        if not hasattr(exc,"evidence"):raise
        d=exc.evidence["depth"]
        rows=exc.evidence["failed"]
        evidence=[]
        for row in rows:
            c=ad.context([row["ids"]])
            initial=ad.initial(c,[row["seed"]])
            with patch.object(ad.m,"initialize_state",return_value=initial.clone()):
                native=ad.m(c.ids,num_steps_pair=(d,0),return_logits=True)["logits"][0,-1]
            evidence.append(dict(row,native_single_nonfinite=int((~torch.isfinite(native)).sum())))
        save(out/"p2-failure.json",dict(depth=d,failed=evidence,batch=exc.evidence["batch"],
                                       finite_gate_pass=False))
        print("P2 numerical gate failed",d,[(r["id"],r["native_single_nonfinite"]) for r in evidence],flush=True)
        return
    from measure import p2
    if len(json.loads((out/"p2-screen.json").read_text())["selected"])==300:p2(ad,out,batch)
