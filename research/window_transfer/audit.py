"""Measure the legacy graph by output-block vector-Jacobian products."""
import numpy as np
import pandas as pd
import torch
from .common import *


def reach(fn,h,b,mb,mr):
    b=b.detach().clone().requires_grad_();mr=mr.detach().clone().requires_grad_()
    z=fn(h,b,mb,mr)
    probe=torch.randn_like(z[:,0])
    mats=[]
    for j in range(N):
        gs=torch.autograd.grad((z[:,j]*probe).sum(),(b,mr),retain_graph=j<N-1)
        mats.append([g.detach().double().square().mean((0,2,3,4,5)).sqrt().cpu().numpy() for g in gs])
    return np.stack(mats)


def run():
    setup();torch.manual_seed(1205)
    (h,b,y),ids,prev,clock=stream('selection')
    h,b,mb,mr=h[1:2],b[1:2],b[:1],y[:1]-b[:1]
    rows=[];diag=[]
    for arm in ('direct1','single1','dy1'):
        m=old_model(arm,42);valid=h.new_ones(1)
        mats=reach(lambda h,b,mb,r:m(h,b,mb,r,valid),h,b,mb,mr)
        for j in range(N):
            for k in range(N):
                for i,src in enumerate(('current_B','previous_R')):
                    val=mats[j,i,k]
                    assert (val>0)==(k<=j or arm!='direct1')
                    rows.append(dict(arm=arm,target=j+1,source=k+1,input=src,gradient_rms=val))
        if arm=='direct1':continue
        # Linear forms evaluated in float64; last physical frame is overwritten by e.
        z=m.encode(h,b,mb,mr,valid).double()
        m=m.double()
        e=torch.randn_like(z[:,0,:,:,:32]);v=torch.randn_like(e)
        interior=lambda x:m.out(z+m.state(x)[:,None])
        response=interior(e+v)-interior(e)
        # Compute a separate automatic JVP for the cross-check.
        _,jac=torch.autograd.functional.jvp(interior,e,v)
        spread=float((response-response[:,:1]).abs().max())
        assert spread<1e-12 and torch.allclose(response,jac,atol=1e-12,rtol=1e-12)
        variation=float((interior(e)[:,1:]-interior(e)[:,:-1]).abs().mean())
        assert variation>0
        diag.append(dict(arm=arm,max_response_difference=spread,jvp_error=float((jac-response).abs().max()),
                         adjacent_baseline_difference=variation,last_lead='separate exact endpoint'))
    pd.DataFrame(rows).to_csv(OUT/'legacy-reach.csv',index=False)
    save_json(OUT/'legacy-I.json',diag)
    print('Measured',len(rows),'block dependencies and',len(diag),'endpoint maps',flush=True)

if __name__=='__main__':run()
