"""Validate the Gaussian equations, causal release, gradient paths and measured deployment cost."""
import argparse
import json

import pandas as pd
import torch

from flow import Native
from .data import ROOT,Episodes
from . import prefix_state_closed as prefix
from . import error_chain_closed as chain
from . import error_chain_shape_replay as shape
from .error_chain import solve
from .simple_res_correspondence_score import load
from .simple_res_dynamics import issue


def dense_check():
    torch.manual_seed(109)
    raw=[torch.randn(2,2,4,2,3,dtype=torch.float64) for _ in range(4)]
    u,b,a,w=raw[0],raw[1],raw[2].exp(),raw[3].exp()
    prior=torch.randn_like(u[:,:,:1])
    offset,factor=solve(u,b,a,w,"joint")
    r=offset+factor*prior
    # Construct a separate dense four-variable least-squares normal equation per grid point.
    delta=torch.eye(4,dtype=u.dtype)-torch.diag(torch.ones(3,dtype=u.dtype),diagonal=-1)
    node=torch.diag_embed(a.movedim(2,-1))
    edge=torch.diag_embed(w.movedim(2,-1))
    y=b.clone();y[:,:,:1]+=prior
    rhs=node@u.movedim(2,-1).unsqueeze(-1)+delta.T@edge@y.movedim(2,-1).unsqueeze(-1)
    ref=torch.linalg.solve(node+delta.T@edge@delta,rhs).squeeze(-1).movedim(-1,2)
    err=float((r-ref).abs().max());assert err<1.e-12
    assert factor.min()>0 and factor.max()<1
    return err


def validate(native,ds,seed):
    ps,_=load("long_pool_fixed",seed,native);ps.requires_grad_(False)
    pr,_=prefix.trained("ordered",seed,12,"closed")
    cn,_=chain.trained("joint",seed,12,"closed")
    seq=ds.load(ds.cases(200,"dev",seed)[:1],40)
    initial=seq[:,:,:20].contiguous();y=seq[:,:,40:60]
    trace=[]
    def called(_,args):
        if len(trace)%4==0:assert args[0].count_nonzero()==0
        trace.append(int(args[1][0]))
    hook=native.net.net.register_forward_pre_hook(called)
    try:
        state=pr.encode(initial)
        first=prefix.release(ps,native,pr,state,initial,0)
        second=prefix.release(ps,native,pr,state,first,1)
        pg,pm=torch.autograd.grad((second-y).square().mean(),(first,state))
        h,prev,raw=chain.release(ps,native,cn,initial,None)
        v,ctx,_=chain.release(ps,native,cn,h,prev)
        assert torch.equal(prev[1],raw[1][:,:,-1:])
        cg,cm=torch.autograd.grad((v-y).square().mean(),(h,prev[1]))
    finally:hook.remove()
    assert min(t.norm() for t in (pg,pm,cg,cm))>0 and trace==[99,66,33,0]*4
    assert all(not p.requires_grad for p in native.net.parameters())
    logical=lambda ts:sum(p.numel()*p.element_size() for p in ts)
    retained=lambda ts:sum(p.storage().size()*p.element_size() for p in ts)
    out=dict(seed=seed,native_calls=trace,zero_start=True,frozen=True,dense_solve_max_error=dense_check(),
             prefix_second_to_first=float(pg.norm()),prefix_second_to_encoding=float(pm.norm()),
             chain_second_to_first=float(cg.norm()),chain_second_to_previous_estimate=float(cm.norm()),
             prefix_state_bytes=logical((state,)),prefix_storage_bytes=retained((state,)),
             chain_state_bytes=logical(ctx),chain_storage_bytes=retained(ctx))
    (ROOT/"results"/f"error_chain_audit_{seed}.json").write_text(json.dumps(out,indent=2)+"\n")
    print(out)


@torch.inference_mode()
def cost(native,ds):
    seed=42
    simple,_=load("long_simple",seed,native);pool,_=load("long_pool_fixed",seed,native)
    pr,_=prefix.trained("ordered",seed,12,"closed");cn,_=chain.trained("joint",seed,12,"closed")
    ch,_=shape.frozen(seed);sh,_,_=shape.read_head("shape",seed)
    models=dict(simple=(simple,),pool=(pool,),prefix=(pool,pr),chain=(pool,cn),shape=(pool,ch,sh))
    for name in ("constant","constant_local","constant_direct"):
        model,_=chain.trained(name,seed,12,"closed")
        models[name]=(pool,model)
    x=ds.load(ds.cases(200,"dev")[:1],0).contiguous()
    def run(arm):
        h=x
        state=pr.encode(x) if arm=="prefix" else None
        for j in range(10):
            if arm in ("simple","pool"):h,_=issue(models[arm][0],native,h,"simple")
            elif arm=="prefix":h=prefix.release(pool,native,pr,state,h,j)
            elif arm in ("chain","constant","constant_local","constant_direct"):
                h,state,_=chain.release(pool,native,models[arm][1],h,state)
            else:h,state=shape.release(native,pool,ch,sh,h,state,"normal")
        return h
    arms=list(models)
    for arm in arms:
        for _ in range(3):run(arm)
    rows=[]
    for rep in range(15):
        i=rep%len(arms)
        for arm in arms[i:]+arms[:i]:
            torch.cuda.synchronize();baseline=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
            start,end=(torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record();final=run(arm);end.record();end.synchronize()
            parameters=[p for m in models[arm] for p in m.parameters()]
            rows.append(dict(arm=arm,repeat=rep,h200_ms=start.elapsed_time(end),extra_peak_bytes=torch.cuda.max_memory_allocated()-baseline,
                             params=sum(p.numel() for p in parameters),weight_bytes=sum(p.numel()*p.element_size() for p in parameters)))
            del final
    df=pd.DataFrame(rows);df.to_csv(ROOT/"results"/"error_chain_runtime.csv",index=False)
    print(df.groupby("arm").median().to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("task",choices=["audit","cost"]);p.add_argument("--seeds",nargs="+",type=int,default=[42,7]);a=p.parse_args()
    native=Native();dev=Episodes("dipred","dev")
    if a.task=="cost":cost(native,dev)
    else:
        for seed in a.seeds:validate(native,dev,seed)
