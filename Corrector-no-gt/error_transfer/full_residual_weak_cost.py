"""Verify propagation orientation and time the released velocity patch on the original sampler."""
import json
from time import perf_counter
import numpy as np
import torch
from .data import Episodes, ROOT
from .full_residual_weak_propagation import FlowRotation, Release, LEADS
from .single_forecast import Forecast
from wake_audit.evaluate import configure


@torch.inference_mode()
def check_orientation():
    torch.manual_seed(48)
    flow=FlowRotation()
    velocity=torch.zeros(1,2,20,32,64,device="cuda")
    velocity[:,0]=.24
    step=flow.step(velocity)
    q=torch.randn(1,1,len(flow.tests),device="cuda",dtype=torch.float64)
    history=[q]
    for _ in range(9):
        history.insert(0,history[0]@step)
    q=torch.cat(history,1)
    base=flow.base(velocity,velocity)
    expected=q[:,-1:]
    future=[]
    for _ in range(20):
        expected=expected@step.transpose(1,2)
        future.append(expected)
    target=torch.cat(future,1)
    target=target-target.mean(1,keepdim=True)
    errors={}
    for arm in ("forward","time","backward"):
        z=flow.design(q,step,arm,base)
        signals=z[:,2:].unflatten(1,(10,LEADS))[:,:,0]
        errors[arm]=float((signals-target[:,None]).square().mean()/target.square().mean())
    assert errors["forward"]<1e-18 and min(errors["time"],errors["backward"])>.1
    return errors


@torch.inference_mode()
def main():
    checks=check_orientation()
    ds=Episodes("dipred","dev")
    x=ds.load(ds.cases(200,"dev")[:1],200)[:,:,:20].contiguous()
    rows=[]
    for driver,arm in (("base","corrected"),("issued","time"),("issued","forward"),("estimated","forward")):
        model=Forecast() if driver=="base" else Release(42,driver,arm)
        native=model.gain.path.native.native if driver=="base" else model.draw.native
        calls=[]
        hook=native.net.net.register_forward_pre_hook(lambda _,args:calls.append(int(args[1][0])))
        try:
            model(x,200)
            assert calls==[99,66,33,0]*10
        finally:
            hook.remove()
        times=[]
        for j in range(14):
            torch.cuda.synchronize()
            if j==2:
                torch.cuda.reset_peak_memory_stats()
            start=perf_counter()
            model(x,200)
            torch.cuda.synchronize()
            if j>=2:
                times.append(1000*(perf_counter()-start))
        params=0 if driver=="base" else sum(z.numel() for z in model.weights.values())
        operator_bytes=0 if driver=="base" else sum(z.numel()*z.element_size() for z in
                                                   (model.flow.tests,model.flow.gradient,model.flow.clock))
        if driver=="estimated":
            params+=sum(z.numel() for z in model.encoder.net.parameters())+model.encoder.weights["parent"].numel()
        rows.append(dict(driver=driver,arm=arm,device=torch.cuda.get_device_name(),actual_native_calls=len(calls),
                         learned_coefficients_used=params, analytical_operator_bytes=operator_bytes,
                         median_ms=float(np.median(times)),p90_ms=float(np.percentile(times,90)),
                         peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20))
        del model
    path=ROOT/"results/full_residual_weak_propagation_cost.json"
    path.write_text(json.dumps(dict(travelling_mode_relative_mse=checks,H200=rows),indent=2)+"\n")


if __name__=="__main__":
    configure("cuda")
    main()
