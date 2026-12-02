"""Check the full deployed strong-map derivative, identity at initialization, and recurrent model cost."""
import json
from time import perf_counter

import numpy as np
import torch

from .data import Episodes, ROOT
from .full_residual_feedback_risk import Correction, Release, cut, path
from .full_residual_matched_age import predict_without_source_donors
from .single_forecast import Forecast
from wake_audit.evaluate import configure


def check():
    data=Episodes("dipred","fit")
    batch=data.cases(200,"fit",42)[:2]
    seq=data.load(batch,200)
    x=seq[:,:,:20].contiguous()
    banned=[b["group"] for b in batch]
    cell=Correction().cuda()
    model=Release(cell)
    with torch.no_grad():
        original=predict_without_source_donors(Forecast(),x,10,batch,lambda *args:None)
        model.begin(x,200,banned)
        ref=torch.cat([model.window(j) for j in range(10)],2)
        identity=float((original-ref).abs().max())
    assert identity<5e-7
    model.begin(x,200,banned)
    parent=model.window(0)
    state=model.state.detach()
    target=seq[:,:,40:60]
    y=model.window(1)
    loss=(y-target).square().mean()
    grad,=torch.autograd.grad(loss,parent)
    radius=.005
    direction=grad/grad.square().mean().sqrt()*radius
    analytical=float((grad*direction).sum())
    assert np.isfinite(analytical) and analytical>1e-7
    finite={}
    with torch.no_grad():
        for eps in (.1,.05,.025):
            vals=[]
            for sign in (-1,1):
                model.model.gain.path.strong.h=(parent.detach()+sign*eps*direction).contiguous()
                model.state=state
                pred=model.window(1)
                vals.append(float((pred-target).double().square().mean()))
            finite[str(eps)]=(vals[1]-vals[0])/(2*eps)
    assert all(v>0 for v in finite.values()) and min(abs(v/analytical-1) for v in finite.values())<.12
    model.begin(x,200,banned)
    p=model.window(0)
    cut(model)
    child=(model.window(1)-target).square().mean()
    assert torch.autograd.grad(child,p,allow_unused=True)[0] is None
    return dict(zero_initial_output_max=identity,child_loss_parent_gradient_norm=float(grad.norm()),
                analytical_directional_derivative=analytical,finite_difference=finite,detached_parent_gradient=None)


@torch.inference_mode()
def costs():
    data=Episodes("dipred","dev")
    x=data.load(data.cases(200,"dev")[:1],200)[:,:,:20].contiguous()
    rows=[]
    for arm in ("strong","delayed"):
        if arm=="strong":
            base=Forecast()
            native=base.gain.path.native.native
            def run():
                return base(x,200)
            params=added_bytes=0
        else:
            net=Correction().cuda()
            net.load_state_dict(torch.load(path("delayed",42),map_location="cuda")["model"])
            model=Release(net)
            native=model.draw.native
            def run():
                model.begin(x,200)
                return torch.cat([model.window(j) for j in range(10)],2)
            params=sum(p.numel() for p in net.parameters())
            added_bytes=sum(p.numel()*p.element_size() for p in net.parameters())
        calls=[]
        hook=native.net.net.register_forward_pre_hook(lambda m,a:calls.append(int(a[1][0])))
        try:
            run()
            assert calls==[99,66,33,0]*10
        finally:
            hook.remove()
        sample=[]
        for i in range(14):
            torch.cuda.synchronize()
            if i==2:
                torch.cuda.reset_peak_memory_stats()
            start=perf_counter()
            run()
            torch.cuda.synchronize()
            if i>=2:
                sample.append(1000*(perf_counter()-start))
        rows.append(dict(arm=arm,median_ms=np.median(sample),p90_ms=np.percentile(sample,90),
                         peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,native_calls=len(calls),
                         additional_parameters=params,additional_parameter_bytes=added_bytes))
        if arm=="strong":
            del base,native
    return rows


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--cost",action="store_true")
    args=parser.parse_args()
    configure("cuda")
    if args.cost:
        data=dict(device=torch.cuda.get_device_name(),H200=costs())
        tag="cost"
    else:
        data=check()
        tag="gradient"
    (ROOT/"results"/f"full_residual_feedback_risk_{tag}.json").write_text(json.dumps(data,indent=2)+"\n")
    print(data)
