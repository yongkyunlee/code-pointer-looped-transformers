"""Compare the sibling's MPS grouped-query attention with CPU math on identical inputs."""
import json
from pathlib import Path
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention as sdpa

def main():
    torch.manual_seed(17)
    rows=[]
    with sdpa_kernel(SDPBackend.MATH):
        for dtype in (torch.float16,torch.float32,torch.bfloat16):
            for batch,length in ((1,5),(1,20),(4,20),(16,20),(16,28)):
                q,k,v=[torch.randn(batch,length,heads,64,dtype=dtype).transpose(1,2)
                       for heads in (32,8,8)]
                gold=sdpa(q.float(),k.float(),v.float(),is_causal=True,enable_gqa=True)
                mq,mk,mv=[t.to("mps") for t in (q,k,v)]
                actual=sdpa(mq,mk,mv,is_causal=True,enable_gqa=True)
                widened=sdpa(mq.float(),mk.float(),mv.float(),is_causal=True,enable_gqa=True).to(dtype)
                repeated=sdpa(mq,mk.repeat_interleave(4,dim=1),mv.repeat_interleave(4,dim=1),is_causal=True)
                row=dict(dtype=str(dtype),batch=batch,length=length)
                for key,val in (("direct",actual),("fp32_accumulation",widened),("repeat_kv",repeated)):
                    row[key]=(val.cpu().float()-gold).abs().max().item()
                rows.append(row)
    path=Path(__file__).resolve().parent/"raw/attention-check.json"
    path.write_text(json.dumps(rows,indent=2)+"\n")
    print(json.dumps(rows))

if __name__=="__main__":
    main()
