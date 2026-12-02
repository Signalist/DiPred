"""Check the single-draw and fixed-energy contracts on the actual carry rollout."""
import argparse
import json
import statistics
import time

import torch

from .data import Episodes, ROOT
from .temporal_orientation import Path, asset, orient, tangent, temporal
from wake_audit.evaluate import configure


@torch.inference_mode()
def audit(x, rows, rule):
    # An exactly orthogonal input with known rotation also checks its sign.
    a=torch.tensor([1.,-1.]*10,device=x.device,dtype=torch.float64)
    b=torch.tensor([1.,1.,-1.,-1.]*5,device=x.device,dtype=torch.float64)
    d=tangent(b,a)
    torch.testing.assert_close(orient(a,d,torch.pi/4),(a+b)/(2**.5))
    torch.testing.assert_close(orient(a,torch.zeros_like(d),.7),a)
    torch.testing.assert_close(orient(torch.zeros_like(a),d,.7),torch.zeros_like(a))
    result={}
    model=Path()
    for noise in (None,873):
        model.begin(x,200)
        seen=[]
        def count(module,args,output):
            seen.extend(args[1].detach().cpu().tolist())
        hook=model.base.gain.path.native.native.net.net.register_forward_hook(count)
        previous=x
        mean_error=power_error=0.
        try:
            for t in range(0,200,20):
                assert torch.equal(previous,model.base.gain.path.strong.h)
                v,p=model.update(t,rows,noise,"carry",rule)
                assert v.isfinite().all()
                if t==0:
                    assert torch.equal(v,p)
                diff=(v.double()-p.double()).mean(2).abs().max()
                power=(temporal(v.double()).square().mean(-1)-temporal(p.double()).square().mean(-1)).abs().max()
                mean_error=max(mean_error,float(diff))
                power_error=max(power_error,float(power))
                previous=v
        finally:
            hook.remove()
        assert seen==[99,66,33,0]*10
        assert mean_error<1e-7 and power_error<1e-8
        result["zero" if noise is None else str(noise)]=dict(denoiser_calls=len(seen),feedback_windows=10,
            first_window_equal=True,max_abs_site_mean_difference=mean_error,max_abs_site_power_difference=power_error)
    return result


@torch.inference_mode()
def benchmark(x,rows,rule):
    from .inflow_observability import Observer
    from .residual_sign_state import issue
    out=[]
    for arm in ("base","carry"):
        m=Path() if arm=="carry" else Observer()
        def run():
            if arm=="base":
                m.gain.begin(x,200,"ordered")
                for t in range(0,200,20):
                    issue(m,t,None)
            else:
                m.begin(x,200)
                for t in range(0,200,20):
                    m.update(t,rows,None,"carry",rule)
        for _ in range(3):
            run()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        times=[]
        for _ in range(15):
            tic=time.perf_counter()
            run()
            torch.cuda.synchronize()
            times.append(1000*(time.perf_counter()-tic))
        params=rule["coef"].numel()+1 if arm=="carry" else 0
        out.append(dict(arm=arm,median_ms=statistics.median(times),p90_ms=float(torch.tensor(times).quantile(.9)),
                        peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                        extra_coefficients=params,hardware=torch.cuda.get_device_name(),batch=len(rows),horizon=200))
        del m
    return out


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("task",choices=("audit","cost"))
    args=ap.parse_args()
    configure("cuda")
    ds=Episodes("dipred","dev")
    rows=ds.cases(200,"dev")[:1]
    x=ds.load(rows,200)[:,:,:20].contiguous()
    rule=torch.load(asset(42),map_location="cuda")["rules"]["carry"]
    result=(audit if args.task=="audit" else benchmark)(x,rows,rule)
    (ROOT/"results"/f"temporal_orientation_{args.task}.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result,flush=True)
