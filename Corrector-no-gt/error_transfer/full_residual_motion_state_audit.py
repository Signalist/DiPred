"""Check spatial sampling gradients and per-window observer costs on the source grid."""
import json
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from .data import ROOT
from .full_residual_motion_state import MotionState,path
from .full_residual_predictive_coordinates import Observer,weight_path
from wake_audit.evaluate import configure


def gradient(device):
    gen=torch.Generator(device=device).manual_seed(71)
    opts=dict(device=device,dtype=torch.float64,generator=gen)
    v=torch.randn(2,16,16,32,**opts)
    q=(torch.rand(2,16,32,2,**opts)*2.3-1.15).requires_grad_()
    d=torch.randn(q.shape,**opts)
    w=torch.randn(v.shape,**opts)
    def f(z):
        return (F.grid_sample(v,z,mode="bilinear",padding_mode="zeros",align_corners=True)*w).sum()
    deriv=(torch.autograd.grad(f(q),q)[0]*d).sum()
    approx=(f(q+1e-7*d)-f(q-1e-7*d))/.0000002
    err=float(abs(deriv-approx)/approx.abs())
    assert err<2e-5
    return err


@torch.inference_mode()
def cost(name):
    torch.manual_seed(913)
    x=torch.randn(1,2,20,16,32,device="cuda")*.03
    h,p,b=[torch.randn_like(x)*.03 for _ in range(3)]
    age=torch.tensor([4],device="cuda")
    if name=="coordinate":
        m=Observer().cuda().eval()
        ck=weight_path(42,"ordered")
        unit=x.square().mean((1,2,3,4)).sqrt()
        run=lambda:m(x,h,p,b,age,unit)
    else:
        m=MotionState(name).cuda().eval()
        ck=path(name,42)
        run=lambda:m(x,20*age)
    m.load_state_dict(torch.load(ck,map_location="cuda")["model"])
    for _ in range(10):
        run()
    torch.cuda.synchronize()
    initial=torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    ms=[]
    for _ in range(40):
        start=perf_counter()
        run()
        torch.cuda.synchronize()
        ms.append(1000*(perf_counter()-start))
    return dict(parameters=sum(p.numel() for p in m.parameters()),checkpoint_bytes=ck.stat().st_size,
                median_ms=float(np.median(ms)),p90_ms=float(np.quantile(ms,.9)),
                peak_forward_extra_mib=(torch.cuda.max_memory_allocated()-initial)/2**20,batch=1,
                native_forward_calls=0)


if __name__=="__main__":
    configure("cuda")
    result=dict(device=torch.cuda.get_device_name(),sample_grid_gradient_relative_error={k:gradient(k) for k in ("cpu","cuda")},
                observer_only={k:cost(k) for k in ("moving","fixed","coordinate")})
    (ROOT/"results/full_residual_motion_state_audit.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result,flush=True)
