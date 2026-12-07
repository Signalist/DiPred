"""Read paired physical clocks and issue a legal short-hindcast-conditioned residual."""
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
from fit_native_order import ROOT
from fit_signed_state import inputs,readouts,schedule
from local_context_operator import SCALE,pool
from native_contribution import OUT as NATIVE,positions
from probe_repeatability import PANEL_NAMES,load_panels
from ridge_data import FOLDS,fold_arrays
from run_innovations import read_json
from score_components import checked
from score_external import GZIP


OUT=ROOT/"physical_delay"
ARMS=("physical_signed","frame_signed","swapped_signed","physical_power","physical_history")
CUTS=(4,6,8)
LAGS=(0,1,2,4)


def rate_tensor(x,rows):
    return torch.as_tensor(rows.rate.to_numpy(),device=x.device,dtype=torch.long)


def observed_grid(x,rate):
    return torch.where(rate.view(-1,1,1,1,1)==1,x[:,:,1::2],x[:,:,-10:]).contiguous()


@torch.no_grad()
def support_features(x,rate,helper):
    h=observed_grid(x,rate)
    prior=[]
    for cut in CUTS:
        pref=h[:,:,:cut].contiguous()
        issued=torch.cat([helper.ff(x)[:,:,:2] for x in pref.split(8)])
        truth=h[:,:,cut:cut+2]
        last=pref[:,:,-1:]
        values=(issued-last,issued.diff(dim=2,prepend=last),
                (last-pref[:,:,-3:-2]).expand_as(issued),truth-issued)
        prior.append((pool(torch.cat(values,dim=1))/SCALE).asinh())
    return torch.cat(prior,dim=2)


def prepare(panel,encoded,helper):
    x=panel["x"]
    rate=rate_tensor(x,panel["rows"])
    feature=encoded["features"][-1]
    physical_time=(torch.arange(-19,1,device=x.device,dtype=x.dtype)[None,:]*rate[:,None]/40)
    age=physical_time[:,None,:,None,None].expand(-1,1,-1,x.shape[3]//4,x.shape[4]//4)
    motion=x.diff(dim=2,prepend=x[:,:,:1])
    history=torch.cat(((pool(torch.cat((x,motion,motion*rate.view(-1,1,1,1,1).reciprocal()),dim=1))
                        /SCALE).asinh(),age),dim=1)
    return feature,history,support_features(x,rate,helper),rate


def retrieve(tokens,rate,mode):
    if mode=="frame_signed":
        spacing=torch.ones_like(rate)
    elif mode=="swapped_signed":
        spacing=rate
    else:
        spacing=3-rate
    lead=torch.arange(20,40,device=tokens.device)
    taps=[]
    for lag in LAGS:
        idx=(lead[None,:]-lag*spacing[:,None]).view(rate.shape[0],1,20,1,1).expand(-1,tokens.shape[1],-1,*tokens.shape[3:])
        taps.append(tokens.gather(2,idx))
    return torch.cat(taps,dim=1)


class PhysicalDelay(nn.Module):
    def __init__(self):
        super().__init__()
        self.past=nn.Sequential(nn.Conv3d(7,8,(1,3,3),padding=(0,1,1)),nn.SiLU())
        self.next=nn.Sequential(nn.Conv3d(12,8,(1,3,3),padding=(0,1,1)),nn.SiLU())
        self.error=nn.Sequential(nn.Conv3d(8,8,(3,3,3),padding=1),nn.SiLU(),nn.Conv3d(8,8,1))
        self.context=nn.Sequential(nn.Conv3d(40,12,(1,3,3),padding=(0,1,1)),nn.SiLU(),nn.Conv3d(12,8,1))
        self.out=nn.Conv3d(16,2,1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self,query,history,support,rate,mode):
        if mode=="physical_history":
            query=torch.cat((query[:,:8],torch.zeros_like(query[:,8:10]),query[:,10:]),dim=1)
        if mode=="physical_power":
            support=torch.cat((support[:,:6],support[:,6:].abs()),dim=1)
        current=self.next(query)
        held=self.past(history)
        state=self.error(support).mean(dim=2,keepdim=True)
        prior=retrieve(torch.cat((held,current),dim=2),rate,mode)
        relation=self.context(torch.cat((prior,state.expand(-1,-1,20,-1,-1)),dim=1))
        delta=self.out(torch.cat((current,relation),dim=1))
        delta=F.interpolate(delta,size=(20,32,64),mode="trilinear",align_corners=True)*SCALE
        return delta-delta.mean(dim=2,keepdim=True),relation


def paired_panels(panels):
    rows=[]
    for scope,p in zip(PANEL_NAMES,panels):
        labels=p["rows"].reset_index(drop=True)
        for (file,boundary), pair in labels.groupby(["file","boundary"]):
            i,j=pair.sort_values("rate").index.to_list()
            assert pair.sort_values("rate").rate.tolist()==[1,2]
            assert torch.equal(p["x"][i,:,1::2],p["x"][j,:,-10:]),(scope,file,boundary,"history")
            assert torch.equal(p["y"][i,:,1::2],p["y"][j,:,:10]),(scope,file,boundary,"target")
            rows.append(dict(scope=scope,file=file,boundary=boundary,group=pair.group.iloc[0],common_frames=10,
                             max_history_error=0.,max_target_error=0.))
    return pd.DataFrame(rows)


def train(q,stream,arm,folder,draws,stamp,seed):
    folder.mkdir(parents=True,exist_ok=True)
    note=folder/"receipt.json"
    if note.is_file():
        old=read_json(note)
        assert old["definition"]==stamp and read_json(folder/"draws.json")==draws
        assert all(sha_file(folder/k)==v for k,v in old["products"].items())
        return
    torch.manual_seed(seed)
    nn_=PhysicalDelay().cuda()
    opt=torch.optim.AdamW(nn_.parameters(),lr=.0004,weight_decay=.001)
    logs=[]
    for step,j in enumerate(draws,1):
        d,state=nn_(*(s[j] for s in stream),arm)
        guess=q["c"][j]+d
        if step==1:
            assert torch.equal(guess,q["c"][j])
        loss=((guess-q["y"][j])/SCALE).square()
        opt.zero_grad(set_to_none=True)
        loss.mean().backward()
        g=nn.utils.clip_grad_norm_(nn_.parameters(),.25)
        bridge=nn_.past[0].weight.grad.norm()
        ctx=nn_.error[0].weight.grad.norm()
        if step==2:
            assert min(ctx.item(),bridge.item())>0.
        opt.step()
        if step in STEPS:
            assert d.mean(dim=2).abs().max().item()<6e-8
            torch.save(nn_.state_dict(),folder/f"step{step}.pt")
        z=(loss.mean(),loss[:,:,0].mean(),loss[:,:,:5].mean(),loss[:,:,-5:].mean(),d.square().mean(),
           state.var(unbiased=False),g,bridge,ctx)
        logs.append([step,*torch.stack(z).detach().cpu().tolist()])
    p=pd.DataFrame(logs,columns=["step","mse","first","early5","late5","energy","state_var","gradient","bridge_grad","support_grad"])
    assert np.isfinite(p.to_numpy()).all()
    p.to_csv(folder/"train.csv",index=False)
    write(folder/"draws.json",draws)
    write(note,dict(definition=stamp,updates=len(logs),parameters=sum(p.numel() for p in nn_.parameters()),
                    products={f.name:sha_file(f) for f in folder.iterdir() if f!=note}))


def restore(folder,step):
    weight=folder/f"step{step}.pt"
    assert sha_file(weight)==read_json(folder/"receipt.json")["products"][weight.name]
    net=PhysicalDelay().cuda().eval()
    net.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True))
    return net


@torch.inference_mode()
def predict(net,stream,arm):
    return torch.cat([net(*s,arm)[0] for s in zip(*(x.split(8) for x in stream))])


def main(seed):
    panels,encoded,identity=load_panels()
    native,secondary=(x/str(seed) for x in (NATIVE,DIRECTION))
    dest=OUT/str(seed)
    dest.mkdir(parents=True,exist_ok=True)
    lock=dest/"definition.json"
    cfg=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"PHYSICAL_DELAY_PROTOCOL.md"),data=identity,seed=seed,
             native_refs=sha_file(native/"receipt.json"),direction_refs=sha_file(secondary/"receipt.json"),
             modes=list(ARMS),steps=list(STEPS),lags=list(LAGS))
    if lock.is_file():
        assert read_json(lock)==cfg
    else:
        write(lock,cfg)
    stamp=sha_file(lock)
    parity=paired_panels(panels)
    parity.to_csv(dest/"physical_pairs.csv",index=False)
    helper=Support()
    prepared=tuple(prepare(p,e,helper) for p,e in zip(panels,encoded))
    pool=extended(dict(encoded[1],streams=prepared[1]),dict(encoded[2],streams=prepared[2]),("c","y"),("streams",))
    fits,records={},[]
    for fold,held in enumerate(FOLDS):
        _,(source,_)=coverage_splits(panels,encoded,held)
        table=source["rows"]
        draws=schedule(source,list(range(len(table))),seed+fold)
        subset=pick(pool,positions(pool,table),table,("c","y"),("streams",))
        evals=[]
        for scope,p,stream in zip(PANEL_NAMES,panels,prepared):
            _,j=fold_arrays(p["rows"].to_dict("records"),held)
            assert not set(table.actual_file)&set(p["rows"].iloc[j].file)
            evals.append((scope,inputs(p,j),p["c"][j],tuple(x[j] for x in stream)))
        for arm in ARMS:
            folder=dest/str(fold)/arm
            train(subset,subset["streams"],arm,folder,draws,stamp,seed)
            fits[f"{fold}/{arm}"]=sha_file(folder/"receipt.json")
            for step in STEPS:
                nn_=restore(folder,step)
                for scope,meta,base,stream in evals:
                    y=base+predict(nn_,stream,arm)
                    records.extend(dict(z,scope=scope) for z in readouts(meta,y,arm,step,seed,"numerical",fold))
            print(seed,fold,arm,"complete",flush=True)
    p=pd.DataFrame(records)
    p=p.assign(first=p.mse.where(p.lead.eq(1)),early5=p.mse.where(p.lead.le(5)),late5=p.mse.where(p.lead.ge(16)))
    ref=checked(secondary,"physical_leads.csv.gz")
    p=pd.concat((p,checked(native,"physical_leads.csv.gz"),ref[ref.arm.isin(("source_base","source_history"))].assign(checkpoint=0)),
                ignore_index=True)
    k=["scope","file","boundary","rate","arm","checkpoint"]
    assert p.groupby(k).lead.nunique().eq(20).all() and not p.duplicated(k+["lead"]).any()
    p.to_csv(dest/"physical_leads.csv.gz",index=False,compression=GZIP)
    write(dest/"receipt.json",dict(definition=stamp,fits=fits,updates=len(fits)*STEPS[-1],new_native_denoises=0,
                                  new_confirmation_opened=0,exact_pairs=len(parity),
                                  products={f.name:sha_file(f) for f in dest.iterdir() if f.is_file() and f.name!="receipt.json"}))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    main(cli.parse_args().seed)
