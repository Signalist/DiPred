"""Test whether lawful fluctuation units account for medium transfer loss."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file,write
from fit_horizon_state import open_cache,save_receipt,verify
from fit_joint_modalities import numeric
from fit_measured_scope import with_columns
from fit_medium_transfer import OUT as CORE,ROOT,STEPS,load_fold,numerically_issued,records
from fit_private import PrivateState
from frame_reference import rate_id
from initial_inputs import fields,sources
from issue_numeric_seed import bind
from local_context_operator import SCALE
from medium_matching import ordered_draws,pair_windows,summarize
from private_state import features
from regime_data import HISTORY
from ridge_data import FOLDS
from run_innovations import read_json
from score_components import checked
from score_external import GZIP

OUT=ROOT/"scaled"
ARMS=(("measured","recurrent_seed"),("numerical","recurrent_seed"),
      ("mixed","recurrent_seed"),("mixed","parallel_seed"))
SEED=42


def normalized(p):
    part=p.data
    x=part["x"]
    physical=(x-x.mean(dim=2,keepdim=True)).square().mean(dim=(1,2,3,4)).sqrt()
    unit=(physical/SCALE).clamp_min(1e-4).view(len(x),1,1,1,1)
    h,b=(part["refs"][k]/unit for k in (HISTORY,"native"))
    view=bind(x/unit,h,b,p.direct/unit,None,part["rows"],(part["features"][0],part["features"][1]/unit))
    first=p.initial/unit.squeeze(2)
    rate=rate_id(view,p.direct)
    cues=features(view,x/unit,first,p.direct/unit,rate)
    recovered=cues[0]*unit.unsqueeze(1)
    comparison=p.features()[0]
    assert (recovered-comparison).abs().max()<1e-6
    return (*cues,unit)


class ScaleState(PrivateState):
    def forward(self,cues,mode):
        *clean,unit=cues
        delta,state,travel=super().forward(*clean,mode)
        return delta*unit,state,travel


def training(directory,cues,base,truth,order,mode,definition):
    if (directory/"receipt.json").exists():
        done=verify(directory)
        assert done["definition"]==definition and read_json(directory/"order.json")==order
        return
    torch.manual_seed(SEED)
    model=ScaleState().cuda()
    ordinary=[p for k,p in model.named_parameters() if k!="coefficients"]
    opt=torch.optim.AdamW([dict(params=ordinary),dict(params=[model.coefficients],lr=.008)],
                          lr=.00055,weight_decay=.001)
    rows=[]
    for j,ix in enumerate(order,1):
        change,state,travel=model(tuple(v[ix] for v in cues),mode)
        out=base[ix]+change
        if j==1:
            assert torch.equal(out,base[ix])
        errors=((out-truth[ix])/SCALE).square()
        opt.zero_grad(set_to_none=True)
        errors.mean().backward()
        g=nn.utils.clip_grad_norm_(model.parameters(),.8)
        state_grad=model.initialize[0].weight.grad.norm()
        if j==2:
            assert state_grad>0
        opt.step()
        scalars=(errors.mean(),errors[:,:,0].mean(),errors[:,:,:5].mean(),errors[:,:,-5:].mean(),
                 change.square().mean(),state.var(),travel.square().mean(),g,state_grad)
        rows.append((j,*torch.stack(scalars).detach().cpu().tolist()))
        if j in STEPS:
            torch.save(model.state_dict(),directory/f"step{j}.pt")
    assert np.isfinite(rows).all()
    log=pd.DataFrame(rows,columns=["step","mse","first","early5","late5","energy","state_var",
                                   "state_output_energy","gradient","state_gradient"])
    log.to_csv(directory/"train.csv",index=False)
    write(directory/"order.json",order)
    save_receipt(directory,"receipt.json",definition=definition,mode=mode,updates=len(rows),
                 parameters=sum(p.numel() for p in model.parameters()))


@torch.inference_mode()
def test(path,step,cues,mode):
    f=path/f"step{step}.pt"
    assert sha_file(f)==read_json(path/"receipt.json")["products"][f.name]
    net=ScaleState().cuda().eval()
    net.load_state_dict(torch.load(f,map_location="cpu",weights_only=True))
    return torch.cat([net(data,mode)[0].cpu() for data in zip(*(x.split(8) for x in cues))])


def run():
    source,groups,extra,proof=sources()
    bank=fields((*source.values(),extra))
    archived=open_cache()
    panels,encoded,values,experts,data=numeric()
    numeric_seed=numerically_issued()
    old=CORE/"42"
    previous=checked(old,"source_matches.csv")
    OUT.mkdir(exist_ok=True)
    spec=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"SCALE_PROTOCOL.md"),base=sha_file(old/"receipt.json"),
              private=sha_file(Path(__import__("private_state").__file__)),archive=proof,numeric=data,
              seed=SEED,steps=list(STEPS),arms=[list(z) for z in ARMS])
    path=OUT/"definition.json"
    if not path.exists():
        write(path,spec)
    assert read_json(path)==spec
    rows,training_units,fits=[],[],{}
    for f,held in enumerate(FOLDS):
        a,b,targets=load_fold(f,held,(source,groups,extra,bank,archived),(panels,encoded,values,experts,numeric_seed))
        matches,registry=pair_windows(summarize(a.data),summarize(b.data),f)
        known=previous[previous.fold.eq(f)].reset_index(drop=True)
        columns=["group","measured_file","numerical_file","measured_boundary","numerical_boundary"]
        assert registry[columns].equals(known[columns])
        orders=ordered_draws(matches,len(a.data["rows"]),STEPS[-1],SEED+f)
        fa,fb=normalized(a),normalized(b)
        cues=tuple(torch.cat((x,y)) for x,y in zip(fa,fb))
        base,truth=torch.cat((a.base(),b.base())),torch.cat((a.data["y"],b.data["y"]))
        cases=[(target,normalized(target)) for target in targets]
        for scope,part,unit in ((a.scope,a,fa[-1]),(b.scope,b,fb[-1]),*((p.scope,p,x[-1]) for p,x in cases)):
            training_units.extend(dict(scope=scope,fold=f,unit=scale,**k) for k,scale in
                                  zip(part.data["rows"][["group","file","boundary","rate"]].to_dict("records"),unit.flatten().tolist()))
        for role,arm in ARMS:
            key=f"{role}/{f}/{arm}"
            directory=OUT/key
            directory.mkdir(exist_ok=True,parents=True)
            assert read_json(old/key/"order.json")==orders[role]
            training(directory,cues,base,truth,orders[role],arm,sha_file(path))
            fits[key]=sha_file(directory/"receipt.json")
            for step in STEPS:
                for panel,q in cases:
                    change=test(directory,step,q,arm)
                    prev=panel.base().cpu()
                    issued=prev+change
                    assert torch.equal(issued[:,:,0],prev[:,:,0])
                    records(rows,panel,f,role+"_"+arm+"_scaled",step,SEED,issued)
            print(f,role,arm,"fluctuation-normalized fit evaluated",flush=True)
    raw=with_columns(pd.DataFrame(rows))
    key=["scope","file","boundary","rate","arm","checkpoint"]
    assert not raw.duplicated(key+["lead"]).any() and raw.groupby(key).lead.nunique().eq(20).all()
    raw.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(training_units).to_csv(OUT/"lawful_scales.csv",index=False)
    save_receipt(OUT,"receipt.json",definition=sha_file(path),fits=fits,updates=len(fits)*STEPS[-1],
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    run()
