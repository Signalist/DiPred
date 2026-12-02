"""Release each learned precision waveform on its own development history and residual state."""
import argparse

import pandas as pd
import torch

from flow import Native,sha
from .contrast_evolution_score import components
from .data import ROOT,Episodes
from .error_chain_shape import ARMS,STEPS,Waveform,paths,frozen
from .metrics import record
from .residual_change_data import observe,expand
from .simple_res_correspondence_score import load
from .simple_res_dynamics import SCALE
from .simple_res_dynamics_score import PERIODS


def read_head(arm,seed):
    selected,end,_=paths(arm,seed)
    assert torch.load(end,map_location="cpu")["step"]==STEPS
    net=Waveform(arm).to(device="cuda",memory_format=torch.channels_last)
    ck=torch.load(selected,map_location="cpu")
    net.load_state_dict(ck["model"])
    return net.eval(),sha(selected),ck["config"]


def release(native,pool,chain,head,h,state,action):
    q,x=observe(pool,native,h)
    last,parent=state if state is not None else (x[:,:,:1],torch.zeros_like(q[:,:,:1]))
    vals=chain.potentials(x,last)
    v,_,_=head(x,*vals,parent,action=action)
    return (q+SCALE*expand(v)).contiguous(),(x[:,:,-1:],v[:,:,-1:])


@torch.inference_mode()
def score(native,ds,arm,seed,action):
    chain,cs=frozen(seed);head,hs,cfg=read_head(arm,seed);pool,ps=load("long_pool_fixed",seed,native)
    assert cfg["chain"]==cs and cfg["pool"]==ps
    rows=[];parts=[];trace=[]
    def count(_,args):
        if not trace:assert args[0].count_nonzero()==0
        trace.append(int(args[1][0]))
    hook=native.net.net.register_forward_pre_hook(count)
    try:
        for c in ds.cases(400,"dev"):
            seq=ds.load([c],400);h=seq[:,:,:20].contiguous();state=None;errors=[]
            for t in range(0,400,20):
                trace.clear();h,state=release(native,pool,chain,head,h,state,action)
                assert trace==[99,66,33,0] and h.isfinite().all()
                y=seq[:,:,20+t:40+t];record(rows,"dipred",seed,"dev",arm,[c],t,h,y);errors.append(h-y)
            for lo,hi in PERIODS:
                parts.append(dict(file=c["file"],condition=c["re"],origin=c["start"],lo=lo,hi=hi,
                                  **components(errors[(lo-1)//20:hi//20])))
    finally:hook.remove()
    stem=ROOT/"results"/f"error_chain_shape_replay_{arm}_{seed}_{action}_dev"
    for d,k in ((rows,"windows"),(parts,"parts")):
        pd.DataFrame(d).assign(head_sha256=hs,chain_sha256=cs,pool_sha256=ps).to_csv(str(stem)+"_"+k+".csv.gz",index=False)
    print(stem.name,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    p.add_argument("--seeds",nargs="+",type=int,default=[42,7]);args=p.parse_args()
    native=Native();ds=Episodes("dipred","dev")
    for s in args.seeds:
        for a in args.arms:
            for action in (("normal","fixed") if a=="shape" else ("normal",)):score(native,ds,a,s,action)
