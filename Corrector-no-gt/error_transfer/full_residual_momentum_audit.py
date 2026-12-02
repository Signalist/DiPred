"""Check the weak velocity tests, original sampler budget, and end-to-end cost of autonomous flux corrections."""
import json
from time import perf_counter
import h5py
import numpy as np
import torch
from flow import RAW, records
from .data import Episodes,ROOT
from .full_residual_momentum import WeakMomentum,Release,dx,dy,DT_OVER_DX
from .single_forecast import Forecast
from wake_audit.evaluate import configure


@torch.inference_mode()
def main():
    torch.manual_seed(21)
    errors=[]
    for radius in (5,9):
        op=WeakMomentum(radius)
        q32=torch.randn(4,20,len(op.tests),device="cuda")
        field32=op.synthesize(q32)
        coeff32,_=op.moments(field32)
        runtime_relative=float((coeff32-q32).norm()/q32.norm())
        assert runtime_relative<.003
        op.tests=op.tests.double()
        op.gradient=op.gradient.double()
        p=torch.randn(4,32,64,device="cuda",dtype=torch.float64)
        grad=torch.stack((dx(p),dy(p)),1).flatten(1)
        err=float((grad@op.tests.T).abs().max())
        z=q32.double()
        field=op.synthesize(z)
        a,_=op.moments(field)
        inverse=float((a-z).abs().max())
        constant=torch.tensor([.29,-.04],device="cuda",dtype=torch.float64).view(1,2,1,1,1).expand(1,2,20,32,64)
        af,force=op.moments(constant)
        null=float(torch.maximum(af.abs().max(),force.abs().max()))
        assert max(err,inverse,null)<2e-5
        errors.append(dict(radius=radius,fields=len(op.tests),pressure_projection_max=err,
                           basis_reconstruction_max=inverse,constant_response_max=null,runtime_float32_projection_relative=runtime_relative))
    geometry=[]
    for row in records("train"):
        with h5py.File(RAW/row["file"]) as f:
            x,y=np.asarray(f["x"])[::2,::2],np.asarray(f["y"])[::2,::2]
            dt=np.median(np.diff(f["t"][:]))
            geometry.append([float(dt),float(np.diff(x,axis=1).mean()),float(np.diff(y,axis=0).mean())])
    assert np.allclose(geometry,[.02,.003421664,-.003421664],rtol=3e-5)
    data=Episodes("dipred","dev")
    x=data.load(data.cases(200,"dev")[:1],200)[:,:,:20].contiguous()
    costs=[]
    for name,radius in (("corrected",None),("motion",5),("ordered",5),("ordered",9)):
        model=Forecast() if radius is None else Release(42,radius,name)
        native=model.gain.path.native.native if radius is None else model.draw.native
        calls=[]
        hook=native.net.net.register_forward_pre_hook(lambda _,args:calls.append(int(args[1][0])))
        try:
            model(x,200)
            assert calls==[99,66,33,0]*10
        finally:
            hook.remove()
        times=[]
        for k in range(15):
            torch.cuda.synchronize()
            if k==3:
                torch.cuda.reset_peak_memory_stats()
            tick=perf_counter()
            model(x,200)
            torch.cuda.synchronize()
            if k>=3:
                times.append(1000*(perf_counter()-tick))
        scalar_count=0 if radius is None else sum(w.numel() for w in model.weights.values())
        operator_bytes=0 if radius is None else sum(v.numel()*v.element_size() for v in (model.operator.tests,model.operator.gradient))
        costs.append(dict(name=name,radius=radius,learned_coefficients=scalar_count,analytical_basis_bytes=operator_bytes,
                          device=torch.cuda.get_device_name(),median_ms=float(np.median(times)),p90_ms=float(np.percentile(times,90)),
                          peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,native_calls=len(calls),
                          saved_bundle_bytes=0 if radius is None else (ROOT/"weights/full_residual_momentum_42.npz").stat().st_size))
        del model
    report=dict(runtime_matmul_tf32=torch.backends.cuda.matmul.allow_tf32,geometry_source_files=len(geometry),geometry=geometry[0],dt_over_dx=DT_OVER_DX,
                tests=errors,H200_single_sample=costs,training_trajectory_windows=2*184*10,
                development_shared_windows=24*10,extra_native_calls_for_pressure_or_flux=0)
    (ROOT/"results/full_residual_momentum_audit.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)


if __name__=="__main__":
    configure("cuda")
    main()
