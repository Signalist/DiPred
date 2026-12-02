"""Verify and time the derivative on the correction actually published by the strong model."""
import json
from time import perf_counter
import numpy as np
import torch

from flow import fields,records
from .data import ROOT
from .full_residual_native_tangent import TangentDraw,wave
from .single_diffusion import SingleDiffusion
from .single_forecast import Forecast
from wake_audit.evaluate import configure


@torch.inference_mode()
def audit():
    prefix = fields([dict(records("train")[2],start=0)],0,20)
    model = Forecast()
    base = SingleDiffusion(model.gain.path.native.native)
    tangent = TangentDraw(base.native)
    model.gain.path.native = tangent
    tangent.reset()
    probes = []
    previous = prefix
    def issued(t,h,p):
        nonlocal previous
        assert torch.equal(previous,h)
        previous = p
        if t in (20,80):
            probes.append((h,tangent.direction,tangent.response,tangent.field))
    labels = []
    def denoised(_,args):
        labels.append(int(args[1][0]))
    hook = base.native.net.net.register_forward_pre_hook(denoised)
    try:
        output = model(prefix,200,observe=issued)
    finally:
        hook.remove()
    assert labels==[99,66,33,0]*10
    model.gain.path.native = base
    native_output = model(prefix,200)
    primal_error = float((native_output-output).abs().max())
    assert primal_error<2e-6
    differences = []
    for age,(h,v,j,b) in zip((2,5),probes):
        exact,_ = base.draw(h)
        assert torch.allclose(b,exact,rtol=1e-5,atol=1e-6)
        for eps in (.03,.01):
            plus,_ = base.draw(h+eps*v)
            minus,_ = base.draw(h-eps*v)
            numeric = (plus-minus)/(2*eps)
            diff = float((numeric-j).norm()/j.norm())
            cosine = float((numeric*j).sum()/(numeric.norm()*j.norm()))
            assert cosine>.995 and diff<.06,(age,eps,diff,cosine)
            differences.append(dict(window=age,eps=eps,relative_error=diff,cosine=cosine))
    timings = {}
    for label,sampler in (("reference",base),("one_tangent",tangent)):
        model.gain.path.native = sampler
        elapsed = []
        for j in range(14):
            if label=="one_tangent":
                tangent.reset()
            torch.cuda.synchronize()
            if j==3:
                torch.cuda.reset_peak_memory_stats()
            then = perf_counter()
            model(prefix,200)
            torch.cuda.synchronize()
            if j>=3:
                elapsed.append((perf_counter()-then)*1000)
        timings[label]=dict(median_ms=float(np.median(elapsed)),p90_ms=float(np.percentile(elapsed,90)),
                            peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
    return dict(primal_max_abs_difference=primal_error,checked_labels=labels,windows=10,device=torch.cuda.get_device_name(),
                finite_differences=differences,extra_finite_difference_draws=8,extra_primal_check_draws=2,
                tangent_windows_after_initial=9,timings=timings)


if __name__=="__main__":
    configure("cuda")
    d = audit()
    (ROOT/"results/full_residual_tangent_audit.json").write_text(json.dumps(d,indent=2)+"\n")
    print(d)
