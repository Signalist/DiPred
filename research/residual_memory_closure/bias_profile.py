"""Measure equivalent bias placement for the new spatial encoder on real PDE activations."""
import time
import numpy as np
import torch
from research.temporal_residual.data import panel
from .common import OUT,MODELS,job,write
from .model import Closure
from .deploy import Predictor


def main():
    h,b,_,_=panel("validation");base=Predictor("short","REF",337);base.reset(h[:10]);p=base.issue(b[:10])
    ck=torch.load(MODELS/"direct-FULL-337-w32.pt",map_location="cpu")
    net=Closure("FULL",32).cuda();net.load_state_dict(ck["weights"])
    layer=net.coarse[2];xs=[]
    handle=layer.register_forward_pre_hook(lambda _,args:xs.append(args[0].detach()))
    with torch.no_grad():net.encode(h[:10],b[:10],p)
    handle.remove();x=xs[0];rows=[];torch.manual_seed(789)
    with job("DILATED-BIAS","CAPTURE-4","numerical-profile",dict(shapes=[1,4,8,10],source="validation",host_profile_samples=479,slow_dilated_samples=404)) as stat:
        for n in (1,4,8,10):
            a=x[:n].contiguous().requires_grad_();direction=torch.randn_like(a)
            def calc(flag):
                layer.explicit_bias=flag;times=[]
                for i in range(4):
                    torch.cuda.synchronize();tic=time.perf_counter();q=layer(a)
                    grads=torch.autograd.grad((q*direction).sum(),[a,layer.weight,layer.bias])
                    torch.cuda.synchronize();times.append(time.perf_counter()-tic)
                return q.detach(),grads,float(np.median(times[1:]))
            q,g,t=calc(False);v,f,u=calc(True)
            rows.append(dict(batch=n,original=t,explicit=u,output_max=float((q-v).abs().max()),
                             gradients=[float((l-r).abs().max()/l.abs().max().clamp_min(1e-12)) for l,r in zip(g,f)]))
        ok=all(r["output_max"]<2e-6 and max(r["gradients"])<2e-5 for r in rows) and rows[1]["explicit"]<.85*rows[1]["original"]
        write(OUT/"bias-profile.json",dict(rows=rows,enabled=bool(ok)))
        stat.update(result="bias-profile.json",enabled=bool(ok))
if __name__=="__main__":main()
