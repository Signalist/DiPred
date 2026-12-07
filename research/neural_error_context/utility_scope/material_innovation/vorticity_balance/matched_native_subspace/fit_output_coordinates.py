"""Test output coordinates with a physically complete learned point correction."""
import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file,write
from data_band import MatchedWindows
from episode_model import UNIT
from fit_episode import FITS,strategy
from fit_hidden import signed_rows
from fit_horizon_state import save_receipt,verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pair_state import ROOT as PRIOR
from fit_response_reliability import assemble
from hidden_cache import HiddenArchive,RECORD,tensor_keys
from medium_matching import matched_ids
from observation_space import components,geometry,inputs,source_covariance
from response_reliability import ResponseInputs,ResponseReliability
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

ROOT=Path(__file__).resolve().parent
ARMS=("unrestricted","structured","shifted")
STEPS=(240,480,960)


@dataclass
class Case:
    forecast: ResponseInputs
    q: torch.Tensor
    other: torch.Tensor

    def view(self,ix,mode):
        geometry=(self.other if mode=="shifted" else self.q)[ix]
        return (*self.forecast.view(ix,"response_signed"),geometry,mode)

    @property
    def anchor(self):
        return self.forecast.anchor

    def __len__(self):
        return len(self.anchor)

    @classmethod
    def prepare(cls,p,ix,archive,ref,proxy,moment):
        z=assemble(p,ix,archive,ref,proxy)
        c=inputs(p,ix)[2]
        return cls(z,geometry(c,moment)[0],geometry(c,moment,"shifted")[0])


class Decoder(ResponseReliability):
    def __init__(self):
        super().__init__()
        self.decode[-1]=nn.Conv3d(18,4,1)
        nn.init.zeros_(self.decode[-1].weight)
        nn.init.zeros_(self.decode[-1].bias)

    def forward(self,current,support,observed,grade,q,mode):
        out,z,w,a=super().forward(current,support,observed,grade,"response_parallel")
        x,y=out.split(2,dim=1)
        if mode=="unrestricted":
            return (x+y)/2**.5
        p,*_=components(x,q)
        k,l,h=components(y,q)
        return p+l+h


@torch.inference_mode()
def predict(model,z,mode):
    return torch.cat([model(*z.view(i,mode)).cpu() for i in torch.arange(len(z)).split(8)])


def fit(path,x,y,held,order,mode,seed,identity,smoke):
    if not smoke and (path/"receipt.json").exists():
        assert verify(path)["definition"]==identity
        return
    torch.manual_seed(seed)
    net=Decoder().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.00065,weight_decay=.001)
    train,valid=[],[]
    for step,ids in enumerate(order,1):
        field=net(*x.view(ids,mode))
        rv=(x.anchor[ids]+field-y[ids]).square()
        opt.zero_grad(set_to_none=True)
        (rv.mean()/UNIT**2).backward()
        grad=nn.utils.clip_grad_norm_(net.parameters(),.8)
        if step==1:
            assert torch.count_nonzero(field)==0
            assert net.decode[-1].weight.grad[:2].norm()>0 and net.decode[-1].weight.grad[2:].norm()>0
        if step==2:
            assert net.visible[0].weight.grad.norm()>0 and net.state[0].weight.grad.norm()>0
        opt.step()
        values=(rv.mean(),rv[:,:,0].mean(),rv[:,:,:5].mean(),rv[:,:,-5:].mean(),
                field.square().mean(),grad,net.decode[-1].weight.grad[:2].norm(),net.decode[-1].weight.grad[2:].norm())
        train.append([step,*torch.stack(values).detach().cpu().tolist()])
        if step in STEPS and not smoke:
            path.mkdir(exist_ok=True,parents=True)
            torch.save(net.state_dict(),path/f"step{step}.pt")
            for p,z in held:
                dx=predict(net,z,mode)
                e=(z.anchor.cpu()+dx-p.data["y"].cpu()).square().mean((1,3,4)).numpy()
                v=pd.DataFrame(e).groupby(p.data["rows"].file.to_numpy()).mean().mean()
                valid.append([step,p.scope,v.mean(),v.iloc[0],v.iloc[:5].mean(),v.iloc[-5:].mean()])
    assert np.isfinite(train).all()
    if not smoke:
        cols=("step","mse","first","early5","late5","correction_energy","gradient","grad_first","grad_second")
        pd.DataFrame(train,columns=cols).to_csv(path/"train.csv",index=False)
        pd.DataFrame(valid,columns=("step","scope","mse","first","early5","late5")).to_csv(path/"validation.csv",index=False)
        save_receipt(path,"receipt.json",definition=identity,updates=len(order),
                     parameters=sum(p.numel() for p in net.parameters()),new_native_denoises=0,new_confirmation_opened=0)


def load(path,step):
    f=path/f"step{step}.pt"
    assert sha_file(f)==read_json(path/"receipt.json")["products"][f.name]
    net=Decoder().cuda().eval()
    net.load_state_dict(torch.load(f,map_location="cpu",weights_only=True))
    return net


def run(seed,smoke):
    bank,archive=MatchedWindows(),HiddenArchive()
    old=FITS/f"measured_prefix_{seed}_480"
    out=ROOT/"structured"/f"measured_{seed}"
    plan=out/"definition.json"
    proof=dict(code={k:sha_file(ROOT/k) for k in ("fit_output_coordinates.py","OUTPUT_COORDINATES.md","observation_space.py")},
               data=bank.provenance,archive=sha_file(RECORD/"receipt.json"),schedule=sha_file(old/"receipt.json"),
               direct=sha_file(PRIOR/"fits"/f"measured_{seed}"/"receipt.json"),seed=seed,arms=list(ARMS))
    if not smoke:
        out.mkdir(exist_ok=True,parents=True)
        if not plan.exists():
            write(plan,proof)
        assert read_json(plan)==proof
    rows,actions,fits=[],[],{}
    for fold in range(len(FOLDS)):
        a,_,targets,matches,_,cutoff,*_=bank.fold(fold)
        ix=matched_ids(matches,len(a.data["rows"]))["measured"]
        x=inputs(a,ix)[2]
        tags=a.data["rows"].iloc[ix].file
        cov=source_covariance([(x,x.new_tensor(1/tags.map(tags.value_counts()).to_numpy()))])
        ref,proxy=strategy("measured",fold,seed,cutoff)
        train=Case.prepare(a,ix,archive,ref,proxy,cov)
        labels=a.data["y"][ix]
        order=read_json(old/str(fold)/"direct_moment"/"order.json")
        assert len(order)==480
        order=order+order
        if smoke:
            for arm in ARMS:
                fit(out,train,labels,[],order[:10],arm,seed,None,True)
            print("All output coordinates start at the identical point and both heads train.",flush=True)
            return
        file_seen=set(tensor_keys(a.data["x"][ix]))
        recorded=[]
        for p in targets:
            assert file_seen.isdisjoint(tensor_keys(p.data["x"]))
            d=Case.prepare(p,slice(None),archive,ref,proxy,cov)
            records(rows,p,fold,"input_anchor",0,seed,d.anchor.cpu())
            recorded.append((p,d))
        for arm in ARMS:
            where=out/str(fold)/arm
            fit(where,train,labels,recorded,order,arm,seed,sha_file(plan),False)
            fits[f"{fold}/{arm}"]=sha_file(where/"receipt.json")
            for step in STEPS:
                model=load(where,step)
                for p,d in recorded:
                    dx=predict(model,d,arm)
                    point=d.anchor.cpu()+dx
                    records(rows,p,fold,arm,step,seed,point)
                    signed_rows(actions,p,arm,"measured",fold,seed,step,point,dx)
            print("Fixed physics and matched full-field decoder coordinates",seed,fold,arm,flush=True)
    raw=with_columns(pd.DataFrame(rows))
    key=["scope","file","boundary","rate","arm","checkpoint","seed"]
    assert not raw.duplicated(key+["lead"]).any() and raw.groupby(key).lead.nunique().eq(20).all()
    raw.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(actions).to_csv(out/"signed_utility.csv.gz",index=False,compression=GZIP)
    save_receipt(out,"receipt.json",definition=sha_file(plan),fits=fits,updates=len(fits)*960,
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--smoke",action="store_true")
    cli.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    a=cli.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32=False
    run(a.seed,a.smoke)
