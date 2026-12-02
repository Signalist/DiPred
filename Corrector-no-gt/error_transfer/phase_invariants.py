"""Check signed frequency, stationary nuisance elimination, native calls and feedback."""
import json

import torch

from .data import ROOT
from .phase_increment_state import DynamicMoments, MeasuredWaves, PhaseForecast
from .probability_audit import prefix


@torch.inference_mode()
def run():
    torch.manual_seed(5223)
    x,rows=prefix()
    uniform=torch.ones_like(x)*.173
    z=MeasuredWaves(uniform,"ordered")
    z.features(uniform,uniform,uniform,0,"ordered")
    null=z.features(uniform,uniform,uniform,20,"ordered").abs().max().item()
    if null>1e-5:raise ValueError("constant velocity predictor produced a mode")
    yy,xx=torch.meshgrid(torch.arange(32,device=x.device),torch.arange(64,device=x.device),indexing="ij")
    t=torch.arange(20,device=x.device)
    angle=2*torch.pi*(xx[None]/16-yy[None]/32)-.26*t[:,None,None]
    plane=torch.stack((.22+.014*angle.cos(),.017*angle.sin()),0)[None]
    measured=MeasuredWaves(plane,"ordered")
    # Physical period 16x32 pixels; zero padding puts it at (ky=-1.5,kx=6).
    estimated=measured.omega[0,-2,6].item()
    if abs(estimated+.26)>.12:raise ValueError(("unrecovered phase",estimated))
    w=[]
    count=3
    dc=torch.randn(2,2,4,8,device=x.device)
    examples=[(torch.randn(2,2,20,4,8,6,device=x.device),torch.randn(2,4,device=x.device),
               torch.randn(2,2,20,4,8,device=x.device)) for _ in range(count)]
    for bias in (dc*0,dc):
        eq=DynamicMoments()
        eq.begin()
        for f,q,y in examples:eq.update(f,q,y+bias[:,:,None],x.new_ones(2))
        eq.finish(x.new_ones(2))
        w.append(eq.solve())
    offset=(w[0]-w[1]).abs().max().item()
    if offset>2e-5:raise ValueError(("stationary supervision leaked",offset))
    audits={}
    model=PhaseForecast()
    native=model.model.base.native.native
    for repeat in (None,137):
        expected=[x]
        log=dict(calls=0,windows=0,max_feedback_gap=0.,max_first_release_gap=0.)
        def enter(module,args):
            log["calls"]+=len(args[1])
            if int(args[1][0])==99:
                log["windows"]+=1
                gap=(args[2]-(expected[0]-native.mean)/native.std).abs().max().item()
                log["max_feedback_gap"]=max(log["max_feedback_gap"],gap)
        def issue(t,h,v,p):
            if not torch.equal(h,expected[0]):raise ValueError("mismatched published history")
            if not t:log["max_first_release_gap"]=(v-p).abs().max().item()
            expected[0]=v
        hook=native.net.net.register_forward_pre_hook(enter)
        try:model.forecast(x,200,rows,repeat,observe=issue)
        finally:hook.remove()
        if (log["calls"],log["windows"],log["max_feedback_gap"],log["max_first_release_gap"])!=(40,10,0,0):raise ValueError(log)
        audits["zero" if repeat is None else str(repeat)]=log
    result=dict(uniform_prefix_max_field=null,synthetic_angular_frequency=-.26,estimated_frequency=estimated,
                time_constant_training_target_max_coefficient_change=offset,rollout=audits)
    (ROOT/"results/phase_increment_invariants.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result,flush=True)


if __name__=="__main__":run()
