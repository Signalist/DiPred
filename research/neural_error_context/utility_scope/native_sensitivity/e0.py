import json,inspect,time
import numpy as np, torch
from sv_paths import HERE,source,sha
from flow import Native,CHECKPOINT
from native_vjp import Sensitivity
from fit_state import device
from state_data import acquire
def main():
    device();native=Native();probe=Sensitivity(native);rec=[]
    for role in ('source_selection','sim_validation'):
        d=source(role);x=d['x'][:2].cuda();bank=d['bank'][:2].cuda()
        eager,feat,_,calls=acquire(native,x);a,b,f=probe.graph(x,True);t=[];v=probe.adjoints(a,b,bank,t)
        assert torch.equal(b.detach(),eager);assert torch.equal(f,feat);assert (v.abs().sum()>0) and torch.isfinite(v).all()
        delta=torch.zeros_like(x);delta[:,:,-4:]=probe.perturbations(x)[0];rows=[]
        for eps in (.1,.03,.01):
            l=native(x-eps*delta);r=native(x+eps*delta)
            for j,sl in enumerate((slice(0,5),slice(15,20))):
                u=probe.direction(bank,sl);fd=((r[:,:,sl]-l[:,:,sl])*u).mean((1,2,3,4))/(2*eps);ad=v[:,:,j,0].mean((1,2,3))
                rows.append(dict(eps=eps,stage=j,ad=ad.tolist(),fd=fd.tolist(),relative_norm=float((ad-fd).norm()/(ad.norm()+1e-14))))
        rec.append(dict(role=role,per_sample_denoiser=4,vjps=2,reference_calls=calls,peak_sensitivity=float(v.abs().max()),finite=rows,times=t))
    result=dict(native_checkpoint=sha(CHECKPOINT),architecture_source=sha(__import__('pathlib').Path(inspect.getfile(type(native.net)))),audit=rec)
    (HERE/'e0.json').write_text(json.dumps(result,indent=2)+'\n');print([(r['role'],min(e['relative_norm'] for e in r['finite'])) for r in rec],flush=True)
if __name__=='__main__':main()
