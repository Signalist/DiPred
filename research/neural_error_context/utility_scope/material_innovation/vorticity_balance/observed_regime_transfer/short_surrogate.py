"""Cross-fit a task-specific short forecaster using only observed prefix/target pairs."""
import argparse

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from acquire_poitiers import sha_file,write
from episode_data import Support
from frame_context import CUTS, coarse, support_raw
from regime_data import ROOT,SCALE,concatenate,datasets
from ridge_data import FOLDS,fold_arrays
from run_innovations import read_json
from score_external import GZIP

OUT=ROOT/"surrogate"
STEPS=(160,320)


class ShortForecaster(nn.Module):
    def __init__(self):
        super().__init__()
        self.prefix=nn.Conv2d(16,24,3,padding=1)
        self.movie=nn.Conv3d(8,16,3,padding=1)
        self.bridge=nn.Conv3d(40,20,3,padding=1)
        self.velocity=nn.Conv3d(20,2,1)
        nn.init.zeros_(self.velocity.weight)
        nn.init.zeros_(self.velocity.bias)

    def forward(self,past,cues):
        h=F.silu(self.prefix(past))[:,:,None].expand(-1,-1,cues.shape[2],-1,-1)
        q=F.silu(self.movie(cues))
        z=self.velocity(F.silu(self.bridge(torch.cat((h,q),dim=1))))
        return F.interpolate(z,size=(4,32,64),mode="trilinear",align_corners=True)*SCALE


@torch.no_grad()
def episodes(p):
    x=p["x"]
    rate=torch.as_tensor(p["rows"].rate.to_numpy(),device=x.device)
    helper=Support()
    vals=[support_raw(v,helper) for v in x.split(8)]
    raw=[tuple(torch.cat(v) for v in zip(*(b[i] for b in vals))) for i in range(len(CUTS))]
    before,query,base,truth,alts=[],[],[],[],[]
    for t,(point,alternative,_) in zip(CUTS,raw):
        past=x[:,:,:t]
        recent=past[:,:,-1:]
        latest=coarse(past[:,:,-6:]-recent).flatten(1,2)
        meta=rate.to(x).view(-1,1,1,1).expand_as(latest[:,:1])
        age=torch.full_like(meta,t/20)
        xpack=torch.cat(((latest/SCALE).asinh(),(coarse(recent).squeeze(2)/SCALE).asinh(),meta,age),dim=1)
        step=torch.diff(point,dim=2,prepend=recent)
        fields=(coarse(torch.cat((point-recent,step,point-alternative),dim=1))/SCALE).asinh()
        lead=torch.arange(1,5,device=x.device,dtype=x.dtype).view(1,1,4,1,1).expand_as(fields[:,:1])
        time=lead*meta[:, :, None]/20
        qpack=torch.cat((fields,lead/4,time),dim=1)
        before.append(xpack)
        query.append(qpack)
        base.append(point)
        truth.append(x[:,:,t:t+4])
        alts.append(alternative)
    return tuple(torch.stack(v,dim=1) for v in (before,query,base,truth,alts))


def draws(rows, allowed, steps, seed):
    allowed=rows.iloc[allowed]
    mapping = {f:{int(b):rows.index.to_numpy().tolist() for b,rows in by.groupby("boundary",sort=True)}
               for f,by in allowed.groupby("file",sort=True)}
    assert all(len(pair)==2 for boundaries in mapping.values() for pair in boundaries.values())
    rng=np.random.default_rng(seed)
    out=[]
    names=sorted(mapping)
    for _ in range(steps):
        files=rng.choice(names,size=min(4,len(names)),replace=False)
        batch=[]
        for f in files:
            boundary=int(rng.choice(sorted(mapping[f])))
            cut=int(rng.integers(len(CUTS)))
            batch.extend((j,cut) for j in mapping[f][boundary])
        out.append(batch)
    return out


def fit(bundle,order,folder,stamp,seed):
    folder.mkdir(parents=True,exist_ok=True)
    rec=folder/"receipt.json"
    if rec.is_file():
        p=read_json(rec)
        assert p["definition"]==stamp and all(sha_file(folder/k)==v for k,v in p["products"].items())
        return
    torch.manual_seed(seed)
    net=ShortForecaster().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0008,weight_decay=.001)
    obs,q,base,truth,_=bundle
    log=[]
    for s,pairs in enumerate(order,1):
        w,c=zip(*pairs)
        d=net(obs[w,c],q[w,c])
        forecast=base[w,c]+d
        if s==1:
            assert torch.equal(forecast,base[w,c])
        loss=((truth[w,c]-forecast)/SCALE).square()
        opt.zero_grad(set_to_none=True)
        loss.mean().backward()
        grad=nn.utils.clip_grad_norm_(net.parameters(),1.)
        readout=net.bridge.weight.grad.norm()
        if s==2:
            assert readout.item()>0
        opt.step()
        log.append([s,*torch.stack((loss.mean(),grad,readout,d.square().mean())).detach().cpu().tolist()])
        if s in STEPS:
            torch.save(net.state_dict(),folder/f"step{s}.pt")
    assert np.isfinite(log).all()
    pd.DataFrame(log,columns=["step","scaled_mse","gradient","bridge_gradient","correction_energy"]).to_csv(
        folder/"train.csv",index=False)
    write(folder/"draws.json",order)
    write(rec,dict(definition=stamp,updates=len(order),params=sum(p.numel() for p in net.parameters()),
        products={p.name:sha_file(p) for p in folder.iterdir() if p!=rec}))


def restore(folder,step=STEPS[-1]):
    p=folder/f"step{step}.pt"
    assert sha_file(p)==read_json(folder/"receipt.json")["products"][p.name]
    m=ShortForecaster().cuda().eval()
    m.load_state_dict(torch.load(p,map_location="cpu",weights_only=True))
    return m


@torch.inference_mode()
def forecasters(bundle,indices,model):
    past,q,base,_,_=bundle
    output=[]
    for offset in range(0,len(indices),8):
        i=indices[offset:offset+8]
        a,b,c=(s[i].flatten(0,1) for s in (past,q,base))
        d=model(a,b)
        output.append((c+d).unflatten(0,(len(i),len(CUTS))))
    return torch.cat(output)


def append_result(rows,bundle,idx,forecast,df,scope,mode,fold,seed,step):
    truth=bundle[3][idx]
    mse=(truth-forecast).square().mean((2,4,5)).cpu().numpy()
    assert mse.shape==(len(idx),len(CUTS),4)
    for j,i in enumerate(idx):
        row=df.iloc[i]
        for c,cut in enumerate(CUTS):
            for t in range(4):
                rows.append(dict(file=row.file,group=row.group,boundary=row.boundary,rate=row.rate,cut=cut,lead=t+1,
                    mse=float(mse[j,c,t]),scope=scope,arm=mode,fold=fold,seed=seed,checkpoint=step))


def load_inputs():
    old,new,provenance=datasets()
    return old,new,episodes(old),episodes(new),provenance


def fit_outer(seed):
    old,new,old_data,new_data,identity=load_inputs()
    dest=OUT/str(seed)
    dest.mkdir(exist_ok=True,parents=True)
    d=dest/"definition.json"
    spec=dict(code=sha_file(__file__),data=identity,protocol=sha_file(ROOT/"SURROGATE_PROTOCOL.md"),
        seed=seed,steps=list(STEPS),groups=[list(g) for g in FOLDS],support_cuts=list(CUTS))
    if d.exists():
        assert read_json(d)==spec
    else:
        write(d,spec)
    stamp=sha_file(d)
    models,records,assignment={},[],[]
    for fold,g in enumerate(FOLDS):
        i,j=fold_arrays(old["rows"].to_dict("records"),g)
        n,_=fold_arrays(new["rows"].to_dict("records"),g)
        panel=concatenate(old,new,i,n)
        bundle=tuple(torch.cat((a[i],b[n])) for a,b in zip(old_data,new_data))
        source=panel["rows"]
        eligible=sorted(source.group.unique())
        assert len(eligible)==4 and set(eligible).isdisjoint(g)
        for part,groups in enumerate((eligible[::2],eligible[1::2],eligible)):
            train_ix=source[source.group.isin(groups)].index.to_list()
            recall=source[~source.group.isin(groups)].index.to_list()
            role=f"{fold}/"+(f"inner{part}" if part<2 else "full")
            folder=dest/role
            order=draws(source,train_ix,STEPS[-1],seed+fold)
            fit(bundle,order,folder,stamp,seed+fold)
            models[role]=sha_file(folder/"receipt.json")
            at=tuple(j) if part==2 else tuple(recall)
            dset,df,tag=(old_data,old["rows"],"outer_held") if part==2 else (bundle,source,"inner_crossfit")
            assert len(at)>0
            for train_group in groups:
                assignment.append(dict(fold=fold,model=role,training_group=train_group,training_windows=len(train_ix),
                    scoring_windows=len(at),scoring_role=tag))
            append_result(records,dset,list(at),dset[2][list(at)],df,tag,"frozen_short",fold,seed,0)
            for step in STEPS:
                p=forecasters(dset,list(at),restore(folder,step))
                append_result(records,dset,list(at),p,df,tag,"learned_short",fold,seed,step)
            print(seed,role,"observed forecasts fitted and scored",flush=True)
    p=pd.DataFrame(records)
    assert not p.duplicated(["file","boundary","rate","cut","lead","scope","fold","arm","checkpoint"]).any()
    p.to_csv(dest/"short_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(assignment).to_csv(dest/"assignment.csv",index=False)
    keys=["scope","fold","file","group","rate","arm","checkpoint"]
    scores=p.groupby(keys,as_index=False).mse.mean()
    scores.to_csv(dest/"short_by_file.csv",index=False)
    view=scores.groupby(["scope","arm","checkpoint","rate"],as_index=False).mse.mean()
    view.to_csv(dest/"short_summary.csv",index=False)
    write(dest/"receipt.json",dict(definition=stamp,fits=models,updates=len(models)*STEPS[-1],new_native_denoises=0,
        new_confirmation_opened=0,products={f.name:sha_file(f) for f in dest.iterdir() if f.is_file() and f.name!="receipt.json"}))
    print(view.to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=42)
    fit_outer(p.parse_args().seed)
