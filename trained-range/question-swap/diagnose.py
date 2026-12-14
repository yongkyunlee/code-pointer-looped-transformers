"""Compare manual and native Parcae on the first nonfinite screening batch."""
import torch
from adapter import Adapter
from gates import PAIRS,buckets,candidate,save
from prepare import BASE

def main():
    ad=Adapter("parcae")
    rows=[dict(candidate(ad,p["id"],p[side],p[answer],p["seed"]),side=side) for p in PAIRS
          for side,answer in (("old","old_answer"),("new","new_answer"),("control","old_answer"))]
    with torch.inference_mode(),ad.math(),ad.precision():
        for part in buckets(rows,24):
            c=ad.context([r["ids"] for r in part])
            initial=ad.initial(c,[r["seed"] for r in part])
            h=initial
            for d in range(1,9):h=ad.step(h,c,d)
            a=ad.read(h,c)
            failed=(~torch.isfinite(a).all(-1)).nonzero().flatten().tolist()
            if failed:
                ref=ad.native(c,initial)
                samples=[]
                for i in failed:
                    row=part[i]
                    cc=ad.context([row["ids"]])
                    start=ad.initial(cc,[row["seed"]])
                    native1=ad.native(cc,start)
                    h=start
                    for d in range(1,9):h=ad.step(h,cc,d)
                    one=ad.read(h,cc)
                    samples.append(dict(id=row["id"],side=row["side"],ids=row["ids"],seed=row["seed"],
                        initial_finite=bool(torch.isfinite(start).all()),native_batch_finite=bool(torch.isfinite(ref[i]).all()),
                        native_one_finite=bool(torch.isfinite(native1).all()),manual_one_finite=bool(torch.isfinite(one).all()),
                        manual_nonfinite=int((~torch.isfinite(a[i])).sum()),native_nonfinite=int((~torch.isfinite(ref[i])).sum())))
                result=dict(batch=len(part),length=c.ids.shape[1],rows=samples)
                print(result,flush=True)
                save(BASE/"raw/parcae/diagnosis.json",result)
                return
        raise RuntimeError("Failed batch did not reproduce")
if __name__=="__main__":main()
