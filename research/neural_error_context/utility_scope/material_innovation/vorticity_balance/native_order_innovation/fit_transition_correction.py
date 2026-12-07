"""Learn a zero-window-mean velocity increment from differences across forecast edges."""
import argparse

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from acquire_poitiers import sha_file,write
from coverage_directions import ROOT_OUT as DIRECTION,coverage_splits
from episode_data import Support
from fit_excitation_coverage import STEPS,extended,pick
from fit_native_order import ROOT,changed
from fit_signed_state import inputs,readouts,schedule
from local_context_operator import SCALE,pool
from native_contribution import OUT as NATIVE,positions
from probe_repeatability import PANEL_NAMES,load_panels
from ridge_data import FOLDS,fold_arrays
from run_innovations import read_json
from score_components import checked
from score_external import GZIP
from support_coordinate_operator import observed


OUT=ROOT/"transition"
MODES=(
    "ordered_signed",
    "ordered_power",
    "reversed_signed",
    "history_signed",
    "direct_centered",
)


def query_view(feature,gap,mode):
    if mode not in ("reversed_signed","history_signed"):
        return feature
    kind="reversed" if mode=="reversed_signed" else "history_query"
    q=feature.clone()
    q[:,8:10]=(changed(gap,kind)/SCALE).asinh()
    return q


def train_tensors(p,existing,hindcast):
    q=existing["features"][-1]
    gap=pool(p["b"]-p["h"])
    assert torch.equal((gap/SCALE).asinh(),q[:,8:10])
    return q,gap,*hindcast


def transition_velocity(signal):
    edges=.5*(signal[:,:,1:]+signal[:,:,:-1])
    padded=F.pad(edges,(0,0,0,0,1,1))
    # The squared operator trace is 10 versus 19 for direct temporal centering.
    return padded.diff(dim=2)*(19/10)**.5


class TransitionCorrection(nn.Module):
    def __init__(self):
        super().__init__()
        self.support=nn.Sequential(nn.Conv3d(13,8,3,padding=1),nn.SiLU(),nn.Conv3d(8,8,1))
        self.query=nn.Sequential(nn.Conv3d(12,12,3,padding=1),nn.SiLU())
        self.state=nn.Conv3d(20,8,1)
        self.decode=nn.Sequential(nn.Conv3d(20,12,3,padding=1),nn.SiLU(),nn.Conv3d(12,2,1))
        nn.init.zeros_(self.decode[-1].weight)
        nn.init.zeros_(self.decode[-1].bias)

    def forward(self,present,gap,withheld,error,mode):
        if mode=="ordered_power":
            error=error.abs()
        support=self.support(torch.cat((withheld,error),dim=1)).mean(dim=2,keepdim=True)
        q=self.query(query_view(present,gap,mode))
        z=self.state(torch.cat((support.expand(-1,-1,q.shape[2],-1,-1),q),dim=1)).tanh()
        field=self.decode(torch.cat((q,z),dim=1))
        field=F.interpolate(field,size=(20,32,64),mode="trilinear",align_corners=True)*SCALE
        if mode=="direct_centered":
            increment=field-field.mean(dim=2,keepdim=True)
        else:
            increment=transition_velocity(field)
        return increment,z


def train(q,obs,mode,folder,draws,stamp,seed):
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/"receipt.json"
    if path.is_file():
        prior=read_json(path)
        assert prior["definition"]==stamp and read_json(folder/"draws.json")==draws
        assert all(sha_file(folder/k)==v for k,v in prior["products"].items())
        return
    torch.manual_seed(seed)
    net=TransitionCorrection().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0004,weight_decay=.001)
    logs=[]
    for step,j in enumerate(draws,1):
        change,z=net(*(u[j] for u in q),mode)
        before=obs["c"][j]
        output=before+change
        if step==1:
            assert torch.equal(before,output)
        loss=((output-obs["y"][j])/SCALE).square()
        opt.zero_grad(set_to_none=True)
        loss.mean().backward()
        g=nn.utils.clip_grad_norm_(net.parameters(),.25)
        sg=net.support[0].weight.grad.norm()
        opt.step()
        if step in (2,160,480):
            assert change.mean(dim=2).abs().max().item()<6e-8
        if step==2:
            assert sg.item()>0.
        cols=(loss.mean(),loss[:,:,0].mean(),loss[:,:,:5].mean(),loss[:,:,-5:].mean(),change.square().mean(),z.var(unbiased=False),
              g,sg,change[:,:,0].square().mean(),change[:,:,-1].square().mean())
        logs.append([step,*torch.stack(cols).detach().cpu().tolist()])
        if step in STEPS:
            torch.save(net.state_dict(),folder/f"step{step}.pt")
    p=pd.DataFrame(logs,columns=["step","mse","first","early5","late5","energy","state_variance","grad","support_grad","first_energy","last_energy"])
    assert np.isfinite(p.to_numpy()).all()
    p.to_csv(folder/"train.csv",index=False)
    write(folder/"draws.json",draws)
    write(path,dict(definition=stamp,updates=len(logs),parameters=sum(p.numel() for p in net.parameters()),
                    products={f.name:sha_file(f) for f in folder.iterdir() if f!=path}))


def restore(folder,step):
    f=folder/f"step{step}.pt"
    assert sha_file(f)==read_json(folder/"receipt.json")["products"][f.name]
    net=TransitionCorrection().cuda().eval()
    net.load_state_dict(torch.load(f,map_location="cpu",weights_only=True))
    return net


@torch.inference_mode()
def predict(q,mode,net):
    return torch.cat([net(*x,mode)[0] for x in zip(*(v.split(8) for v in q))])


def run(seed):
    panels,encoded,identity=load_panels()
    source=NATIVE/str(seed)
    direction=DIRECTION/str(seed)
    dest=OUT/str(seed)
    dest.mkdir(parents=True,exist_ok=True)
    lock=dest/"definition.json"
    cfg=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"TRANSITION_PROTOCOL.md"),data=identity,seed=seed,
             controls=sha_file(source/"receipt.json"),direction_fit=sha_file(direction/"receipt.json"),modes=list(MODES),
             steps=list(STEPS))
    if lock.is_file():
        assert read_json(lock)==cfg
    else:
        write(lock,cfg)
    stamp=sha_file(lock)
    helper=Support()
    prepared=tuple(train_tensors(p,e,observed(p,helper)) for p,e in zip(panels,encoded))
    scope_data=extended(dict(encoded[1],streams=prepared[1]),dict(encoded[2],streams=prepared[2]),("c","y"),("streams",))
    scores,weights=[],{}
    for fold,held in enumerate(FOLDS):
        _,(roster,_)=coverage_splits(panels,encoded,held)
        table=roster["rows"]
        q=pick(scope_data,positions(scope_data,table),table,("c","y"),("streams",))
        draws=schedule(roster,list(range(len(table))),seed+fold)
        cases=[]
        for scope,p,streams in zip(PANEL_NAMES,panels,prepared):
            _,j=fold_arrays(p["rows"].to_dict("records"),held)
            assert not set(table.actual_file)&set(p["rows"].iloc[j].file)
            cases.append((scope,inputs(p,j),p["c"][j],tuple(s[j] for s in streams)))
        for mode in MODES:
            f=dest/str(fold)/mode
            train(q["streams"],q,mode,f,draws,stamp,seed)
            weights[f"{fold}/{mode}"]=sha_file(f/"receipt.json")
            for step in STEPS:
                model=restore(f,step)
                for scope,meta,center,data in cases:
                    advance=predict(data,mode,model)
                    assert advance.mean(dim=2).abs().max().item()<6e-8
                    scores.extend(dict(z,scope=scope) for z in readouts(meta,center+advance,mode,step,seed,"numerical",fold))
            print(seed,fold,mode,"complete",flush=True)
    p=pd.DataFrame(scores)
    p=p.assign(first=p.mse.where(p.lead.eq(1)),early5=p.mse.where(p.lead.le(5)),late5=p.mse.where(p.lead.ge(16)))
    base=checked(source,"physical_leads.csv.gz")
    extra=checked(direction,"physical_leads.csv.gz")
    p=pd.concat((p,base,extra[extra.arm.isin(("source_base","source_history"))].assign(checkpoint=0)),ignore_index=True)
    k=["scope","file","boundary","rate","arm","checkpoint"]
    assert p.groupby(k).lead.nunique().eq(20).all() and not p.duplicated(k+["lead"]).any()
    p.to_csv(dest/"physical_leads.csv.gz",index=False,compression=GZIP)
    write(dest/"receipt.json",dict(definition=stamp,fits=weights,updates=len(weights)*STEPS[-1],new_native_denoises=0,
                                   new_confirmation_opened=0,
                                   products={f.name:sha_file(f) for f in dest.iterdir() if f.is_file() and f.name!="receipt.json"}))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    run(cli.parse_args().seed)
