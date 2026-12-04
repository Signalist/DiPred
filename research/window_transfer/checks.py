"""Intervene on legal inputs, test cold fallback, gradients and endpoint clocks."""
import inspect
import numpy as np
import pandas as pd
import torch
from research.structured_residual.core import Native
from .common import *
from .train import restored
from .predict import Session
from .model import predict_increment
from .audit import reach


def graph():
    setup();torch.manual_seed(1206)
    (h,b,y),ids,prev,t=stream('selection')
    first=inputs(h,b,y,prev,t)
    args=tuple(v[1:2] for v in first)
    h,b,mb,mr,valid,clock=args
    rows=[]
    for arm in ('PD','PF','GD','GF'):
        m=restored(arm,42)
        def f(h,b,mb,mr):
            return m(h,b,mb,mr,valid,clock)
        mats=reach(f,h,b,mb,mr)
        for j in range(N):
            for k in range(N):
                for i,src in enumerate(('current_B','previous_R')):
                    value=mats[j,i,k]
                    expected=k<=j or (arm[0]=='G' if i==0 else arm[1]=='F')
                    assert (value>0)==expected,(arm,j,k,src,value)
                    rows.append(dict(arm=arm,target=j+1,source=k+1,input=src,gradient_rms=value))
    pd.DataFrame(rows).to_csv(OUT/'access-reach.csv',index=False)


def final():
    setup();torch.manual_seed(1207)
    lock=read_json(OUT/'freeze.json')
    (h,b,y),ids,prev,t=stream('selection')
    args=tuple(v[1:2] for v in inputs(h,b,y,prev,t))
    boundaries=[];sessions=[]
    for arm in ['linear','single','two','latent']+(['four'] if lock['four_gate'] else []):
        model=restored(arm,42)
        z=model.current(*args[:2])
        src=model.source(*args[:4],None);z=z+model.read(z,src,args[-1]);z=(z+model.mix(z)).double()
        model=model.double()
        e=torch.randn(1,8,16,32,dtype=z.dtype,device=z.device)
        perturb=torch.randn_like(e)
        change=model.decode(z,e+perturb)-model.decode(z,e)
        spread=float((change-change[:,:1]).abs().max())
        assert (spread<1e-11)==(arm=='linear')
        endpoints=[];phases=[]
        he=model.terminal.register_forward_hook(lambda m,x,out:endpoints.append(out.detach()))
        hp=model.phase.register_forward_pre_hook(lambda m,x:phases.append(x[0].detach().tolist()))
        pred=model.conditioned(z)
        he.remove();hp.remove()
        sched=[i*L//model.rounds for i in range(model.rounds)]
        np.testing.assert_allclose(phases,[[j/L,j*DT] for j in sched])
        if arm!='latent':
            assert not model.at(z,e,0).any() and torch.equal(model.at(z,e,L),e)
            last=patches(pred[:,-1:,:,-1:])[:,0]
            assert torch.equal(last,endpoints[-1])
        boundaries.append(dict(arm=arm,repeat_spread=spread,schedule=sched,physical_end_anchored=arm!='latent'))
    for arm in lock['arms']:
        s=Session(arm,42,adapt=True)
        def run(shift):
            s.reset();assert s.steps==0 and s.prev is s.pending is None and not s.opt.state
            z=s.issue(h[:1],b[:1],float(t[0]));savedargs,base,_=s.pending
            if arm!='always':assert torch.equal(z,base)
            yy=y[:1]+shift
            s.reveal(yy);assert s.last_snapshot is savedargs and s.steps==int(arm=='always')
            next_z=s.issue(yy[:,-1],b[1:2],float(t[1]))
            snap=s.pending[0]
            s.reveal(y[1:2])
            assert snap is s.last_snapshot and s.steps==1+int(arm=='always')
            return z,next_z
        a,c=run(0);b0,d=run(.001)
        assert torch.equal(a,b0)
        sessions.append(dict(arm=arm,cold_equals_base=arm!='always',future_does_not_change_issue=True,
                             first_reveal_steps=int(arm=='always'),issued_second_changed=bool((c!=d).any())))
    # All members of the learned no-history control must ignore previous residuals.
    for arm in ('none','always','oldB'):
        m=restored(arm,42);a=predict_increment(m,*args)
        alt=list(args);alt[3]=alt[3]+torch.randn_like(alt[3])
        if arm!='oldB':alt[2]=torch.randn_like(alt[2])
        assert torch.equal(a,predict_increment(m,*alt))
    # Normal physical entry regenerates 10 blocks from H and never accepts Y.
    s=Session('GF',42);z=s.forecast(h[:1],float(t[0]));assert z.shape==(1,2,L,32,64) and s.native.calls==N
    s.reveal_fields(flat(y[:1]));second=s.forecast(y[:1,-1],float(t[1]))
    assert torch.isfinite(second).all() and s.native.calls==2*N
    assert list(inspect.signature(Session.issue).parameters)==['self','h','b','issue_time']
    save_json(OUT/'causality.json',dict(boundaries=boundaries,sessions=sessions,backbone_calls=2*N))


if __name__=='__main__':
    import sys
    (graph if sys.argv[1]=='graph' else final)()
