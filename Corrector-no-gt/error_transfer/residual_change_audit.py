"""Check physical-unit memory, sampling calls, feedback gradients, and incremental cost."""
import argparse
import json

import numpy as np
import pandas as pd
import torch

from flow import Native,sha
from .data import ROOT,Episodes
from .residual_change_closed import build,paths,release
from .residual_change_data import segments,expand
from .simple_res_correspondence_score import load
from .simple_res_dynamics import issue
from .contrast_evolution import use_contrast,release as contrast_release


def heads(seed,native):
    pool,poolsha=load("long_pool_fixed",seed,native)
    pool.requires_grad_(False)
    nets={}
    for arm in ("evolve","reset","flat"):
        model,_=build(arm,seed,12)
        f,_,_=paths(arm,seed,12);model.load_state_dict(torch.load(f,map_location="cpu")["model"])
        nets[arm]=model.eval()
    return pool,nets


def audit(native,ds):
    pool,nets=heads(42,native);head=nets["evolve"]
    x=ds.load(ds.cases(200,"dev")[:1],60)[:,:,:20].contiguous()
    trace=[]
    def called(_,args):
        if len(trace)%4==0:assert args[0].count_nonzero()==0
        trace.append(int(args[1][0]))
    hook=native.net.net.register_forward_pre_hook(called)
    try:
        first,q1,z1=release(pool,native,head,x,None)
        second,q2,z2=release(pool,native,head,first,z1)
        assert trace==[99,66,33,0]*2
        gh,gm=torch.autograd.grad(second.square().mean(),(first,z1))
        assert min(gh.norm(),gm.norm())>0
    finally:hook.remove()
    assert all(not p.requires_grad for p in native.net.parameters())
    with torch.inference_mode():
        q,ctx,_=contrast_release(pool,native,x,None,"dynamic")
        calc,_=issue(pool,native,x,"simple")
        assert torch.equal(q,calc)
        cur,_,(full,g,d)=contrast_release(pool,native,q,ctx,"dynamic",True)
        alt,_,_=contrast_release(pool,native,q,ctx,"initial_sign")
        assert torch.equal(cur,full)
        chosen=use_contrast(d,ctx,"initial_sign")
        assert torch.equal(chosen.abs(),d.abs())
        assert torch.equal(alt,full+g*(chosen-d))
        point=native(q)
        m4=torch.cat((q[:,:,-4:],point[:,:,:16]),2).mean(2,keepdim=True)
        m20=q.mean(2,keepdim=True)
        diff=float((.5*(m4-m20)-d).abs().max())
        assert diff<1.e-7
        assert torch.allclose(segments(expand(z1.detach())),z1,rtol=1.e-6,atol=1.e-8)
    state_bytes=z1.numel()*z1.element_size()
    out=dict(calls=trace,backbone_frozen=True,second_to_first_output_grad=float(gh.norm()),
             second_to_first_state_grad=float(gm.norm()),max_contrast_roundoff=diff,sign_control_preserves_magnitude=True,
             first_window_matches_original=True,residual_state_bytes=state_bytes,head_params=sum(p.numel() for p in head.parameters()),
             readout_checkpoint_bytes=paths("evolve",42,12)[0].stat().st_size)
    (ROOT/"results"/"residual_change_audit.json").write_text(json.dumps(out,indent=2)+"\n")
    print(out)


@torch.inference_mode()
def cost(native,ds):
    pool,nets=heads(42,native);simple,_=load("long_simple",42,native)
    x=ds.load(ds.cases(200,"dev")[:1],20)[:,:,:20].contiguous()
    arms=("simple","pool_fixed","evolve","reset","flat")
    def run(arm):
        h=x;state=None
        for _ in range(10):
            if arm in ("simple","pool_fixed"):
                h,_=issue(simple if arm=="simple" else pool,native,h,"simple")
            else:
                h,_,state=release(pool,native,nets[arm],h,state)
        return h
    for arm in arms:
        for _ in range(3):run(arm)
    rows=[]
    for repeat in range(15):
        for arm in arms[repeat%5:]+arms[:repeat%5]:
            torch.cuda.synchronize();baseline=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
            start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record();h=run(arm);end.record();end.synchronize()
            params=3042+(sum(p.numel() for p in nets[arm].parameters()) if arm in nets else 0)
            rows.append(dict(arm=arm,repeat=repeat,h200_ms=start.elapsed_time(end),params=params,
                             extra_peak_bytes=torch.cuda.max_memory_allocated()-baseline))
            del h
    out=pd.DataFrame(rows);out.to_csv(ROOT/"results"/"residual_change_runtime.csv",index=False)
    print(out.groupby("arm").median(numeric_only=True).to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("task",choices=("audit","cost"));a=p.parse_args()
    native=Native();ds=Episodes("dipred","dev")
    (audit if a.task=="audit" else cost)(native,ds)
