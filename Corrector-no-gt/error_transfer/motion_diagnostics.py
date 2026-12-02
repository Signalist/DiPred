"""Check source-trained routing of observed signed tendencies, footprints and the single-path budget."""
import json

import pandas as pd
import torch

from .aperture_transport import Aperture,asset as aperture_asset,tendency
from .data import Episodes, ROOT, groups
from .motion_likelihood import ASSET, Evidence, RATES, Router


@torch.inference_mode()
def pretext():
    data=Episodes("dipred","dev")
    rows=data.cases(200,"dev")
    model=Router().cuda().eval()
    model.load_state_dict(torch.load(ASSET,map_location="cuda")["weights"])
    ev=Evidence("cuda")
    out=[]
    for batch in groups(rows,4):
        s=data.load(batch,28)
        x=s[:,:,:20]
        f=ev.make(x)
        prob=model(f)
        uniform=torch.ones_like(prob)/len(RATES)
        grid,valid=ev.paths(x.mean(2),24)
        ids=[3,11,23]
        values=ev.pull(ev.replicated(tendency(x)),grid[:,:,ids])*valid[:,:,:,ids]
        target=torch.stack([tendency(s[:,:,:21+i]) for i in ids],2)
        for name,routes in (("learned",prob),("uniform",uniform),("relabel",prob.roll(2,1)),("likelihood",(-2*f[:,:len(RATES)]).softmax(1))):
            prediction=(routes[:,:,None,None]*values).sum(1)
            mse=(prediction-target).square().mean((1,3,4))
            work=(prediction*target).mean((1,3,4))
            for j,row in enumerate(batch):
                for lead,i in enumerate(ids):
                    out.append(dict(file=row["file"],origin=row["start"],condition=row["re"],arm=name,lead=i+1,
                                    mse=float(mse[j,lead]),signed_work=float(work[j,lead]),
                                    entropy=float(-(routes[j]*routes[j].clamp_min(1e-9).log()).sum(0).mean())))
    frame=pd.DataFrame(out)
    frame.to_csv(ROOT/"results/motion_routing_pretext.csv.gz",index=False)
    print(frame.groupby(["arm","lead","condition","file"]).mse.mean().groupby(["arm","lead","condition"]).mean().groupby(["arm","lead"]).mean().to_string(),flush=True)


@torch.inference_mode()
def audit():
    from flow import fields,records
    x=fields([dict(records("development")[0],start=0)],0,20)
    model=Aperture("ordered")
    w=torch.load(aperture_asset("ordered",42),map_location="cuda")["w"]
    model.begin(x,200,None)
    expected=[x]
    native=model.path.path.native.native
    counts=[]
    def check(module,args):
        counts.extend(args[1].tolist())
        if int(args[1][0])==99:assert torch.equal(args[2],(expected[0]-native.mean)/native.std)
    hook=native.net.net.register_forward_pre_hook(check)
    largest_mean=largest_outside=0.
    active=0
    try:
        for t in range(0,200,20):
            h=model.path.path.strong.h
            _,_,mask=model.clocks(h,t)
            v,p,_,_=model.step(t,w)
            d=v-p
            if not t:assert torch.equal(v,p)
            outside=(mask==0).expand_as(d)
            if outside.any():largest_outside=max(largest_outside,float(d[outside].abs().max()))
            active+=int((d!=0).sum())
            largest_mean=max(largest_mean,float(d.mean(2).abs().max()))
            expected[0]=v
    finally:hook.remove()
    if counts!=[99,66,33,0]*10 or largest_outside!=0 or largest_mean>1e-6 or not active:
        raise ValueError((len(counts),largest_outside,largest_mean,active))
    result=dict(denoiser_calls=len(counts),input_equals_previous_publication=True,max_outside_observed_support=largest_outside,
                max_increment_time_mean=largest_mean,nonzero_increment_entries=active)
    (ROOT/"results/aperture_transport_audit.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result,flush=True)


if __name__=="__main__":
    pretext()
    audit()
