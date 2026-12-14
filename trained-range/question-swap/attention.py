"""Match the archived CUDA math-SDPA FP32 reduction on MPS."""
from contextlib import contextmanager
from unittest.mock import patch

import torch
import torch.nn.functional as F

@contextmanager
def fp32_attention():
    original=F.scaled_dot_product_attention
    def attention(query,key,value,*args,**kwargs):
        dtype=query.dtype
        if query.device.type!="mps" or dtype==torch.float32:
            return original(query,key,value,*args,**kwargs)
        args=list(args)
        if args and isinstance(args[0],torch.Tensor) and args[0].is_floating_point():
            args[0]=args[0].float()
        mask=kwargs.get("attn_mask")
        if isinstance(mask,torch.Tensor) and mask.is_floating_point():
            kwargs["attn_mask"]=mask.float()
        return original(query.float(),key.float(),value.float(),*args,**kwargs).to(dtype)
    with patch.object(F,"scaled_dot_product_attention",attention):
        yield
