"""Verify native identity, end-to-end history gradients, and online decoder readout costs."""
import argparse
import json

import pandas as pd
import torch

from flow import Native
from .data import ROOT,Episodes
from .decoder_residual_closed import trained,release
from .decoder_residual_data import ARMS,TAG,observe
from .simple_res_correspondence_score import load
from .simple_res_dynamics import issue


def audit(native,dev,seed):
    pool,ps=load("long_pool_fixed",seed,native);pool.requires_grad_(False)
    truth=dev.load(dev.cases(200,"dev")[:1],40)
    x=truth[:,:,:20].contiguous()
    stages=[]
    def record(_,args):
        if len(stages)%4==0:assert args[0].count_nonzero()==0
        stages.append(int(args[1][0]))
    hook=native.net.net.register_forward_pre_hook(record)
    rows={}
    try:
        with torch.no_grad():
            expected,_=issue(pool,native,x,"simple")
            whole,c,inputs=observe(native,pool,x)
            assert torch.equal(whole,expected)
            for arm in ARMS:
                direct,context,aux=observe(native,pool,x,arm)
                assert torch.equal(direct,whole) and torch.equal(c,context)
                gap=float((aux-inputs[arm]).abs().max())
                assert gap<4.e-6
                rows[arm]={"max_input_cache_gap":gap}
        for arm in ARMS:
            head,_,cfg=trained(arm,seed,16,"closed")
            assert cfg["pool"]==ps
            first,_,_=release(native,pool,head,x,arm)
            signal=[]
            def save(_,args):
                if arm=="latent":signal.append(args[0])
            handle=native.net.net.out.register_forward_pre_hook(save)
            try:
                second,_,_=release(native,pool,head,first,arm)
            finally:
                handle.remove()
            loss=(second-truth[:,:,40:]).square().mean()
            grad=torch.autograd.grad(loss,[first]+signal[-2:])
            assert all(v.norm()>0 for v in grad)
            rows[arm].update(previous_release_grad=float(grad[0].norm()),
                             native_hidden_grads=[float(g.norm()) for g in grad[1:]])
    finally:
        hook.remove()
    assert stages==[99,66,33,0]*(5+2*len(ARMS))
    assert all(not p.requires_grad for p in native.net.parameters())
    out=dict(seed=seed,calls=stages,backbone_frozen=True,exact_native_output=True,arms=rows)
    (ROOT/"results"/f"{TAG}_audit_{seed}.json").write_text(json.dumps(out,indent=2)+"\n")


@torch.inference_mode()
def measure(native,dev):
    seed=42
    simple,_=load("long_simple",seed,native);pool,_=load("long_pool_fixed",seed,native)
    added={arm:trained(arm,seed,16,"closed")[0] for arm in ARMS}
    x=dev.load(dev.cases(200,"dev")[:1],0).contiguous()
    modes=("simple","pool_fixed",*ARMS)
    def run(arm):
        h=x
        for _ in range(10):
            if arm in added:h,_,_=release(native,pool,added[arm],h,arm)
            else:h,_=issue(simple if arm=="simple" else pool,native,h,"simple")
        return h
    for arm in modes:
        for _ in range(3):run(arm)
    rows=[]
    for trial in range(15):
        i=trial%len(modes)
        for arm in modes[i:]+modes[:i]:
            torch.cuda.synchronize()
            base=torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            start,end=(torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record();h=run(arm);end.record();end.synchronize()
            models=(simple,) if arm=="simple" else ((pool,added[arm]) if arm in added else (pool,))
            ps=[p for net in models for p in net.parameters()]
            rows.append(dict(arm=arm,trial=trial,h200_ms=start.elapsed_time(end),
                             peak_mib=(torch.cuda.max_memory_allocated()-base)/2**20,
                             params=sum(p.numel() for p in ps),weight_bytes=sum(p.numel()*p.element_size() for p in ps)))
            del h
    df=pd.DataFrame(rows)
    df.to_csv(ROOT/"results"/f"{TAG}_runtime.csv",index=False)
    print(df.groupby("arm").median().to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=("audit","cost"))
    a=p.parse_args()
    n=Native();d=Episodes("dipred","dev")
    if a.task=="audit":
        for seed in (42,7):audit(n,d,seed)
    else:measure(n,d)
