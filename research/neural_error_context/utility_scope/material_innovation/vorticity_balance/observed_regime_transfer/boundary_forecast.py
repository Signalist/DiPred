"""Issue genuine four-frame auxiliary forecasts from the current observed history."""
import argparse

import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from episode_data import Support
from frame_context import coarse
from regime_data import ROOT,SCALE,concatenate
from ridge_data import FOLDS,fold_arrays
from run_innovations import read_json
from score_external import GZIP
from short_surrogate import OUT as SHORT,load_inputs,restore

OUT=ROOT/"boundary_assay"


@torch.no_grad()
def boundary_inputs(prefix,rate,helper):
    assert prefix.shape[2]==16
    point, alternatives=helper.forecasts(prefix.contiguous())
    recent=prefix[:,:,-1:]
    latest=coarse(prefix[:,:,-6:]-recent).flatten(1,2)
    pace=rate.to(prefix).view(-1,1,1,1).expand_as(latest[:,:1])
    age=torch.full_like(pace,16/20)
    history=torch.cat(((latest/SCALE).asinh(),(coarse(recent).squeeze(2)/SCALE).asinh(),pace,age),dim=1)
    step=torch.diff(point,dim=2,prepend=recent)
    contrast=(coarse(torch.cat((point-recent,step,point-alternatives[:,:,0]),dim=1))/SCALE).asinh()
    lead=torch.arange(1,5,device=point.device,dtype=point.dtype).view(1,1,4,1,1).expand_as(contrast[:,:1])
    cue=torch.cat((contrast,lead/4,lead*pace[:,:,None]/20),dim=1)
    return point,history,cue


def pack(p,scope="full"):
    values=[]
    rate=torch.as_tensor(p["rows"].rate.to_numpy(),device=p["x"].device)
    helper=Support()
    source=p["x"][:,:,4:] if scope=="full" else p["x"][:,:,:16]
    for a,b in zip(source.split(8),rate.split(8)):
        values.append(boundary_inputs(a,b,helper))
    return tuple(torch.cat(v) for v in zip(*values))


@torch.inference_mode()
def infer(raw,indices,net):
    c,x,q=raw
    chunks=[]
    for start in range(0,len(indices),8):
        j=indices[start:start+8]
        chunks.append(c[j]+net(x[j],q[j]))
    return torch.cat(chunks)


def crossfit(train,held,train_raw,held_raw,root,receipt,fold):
    frame=train["rows"]
    available=set()
    learned=torch.empty_like(train_raw[0])
    groups=sorted(frame.group.unique())
    for k,g in enumerate((groups[::2],groups[1::2])):
        key=f"{fold}/inner{k}"
        folder=root/key
        assert sha_file(folder/"receipt.json")==receipt["fits"][key]
        ids=frame[~frame.group.isin(g)].index.to_list()
        assert available.isdisjoint(ids)
        available.update(ids)
        learned[ids]=infer(train_raw,ids,restore(folder))
    assert len(available)==len(frame) and learned.isfinite().all()
    key=f"{fold}/full"
    folder=root/key
    assert sha_file(folder/"receipt.json")==receipt["fits"][key]
    issued=infer(held_raw,list(range(len(held["rows"]))),restore(folder))
    return learned,issued


def subset(p,idx):
    return {"rows":p["rows"].iloc[idx].reset_index(drop=True),**{k:p[k][idx] for k in ("x","c","y","h","b")}}


def issue_data(seed):
    old,new,old_steps,_,identity=load_inputs()
    old_raw,new_raw=pack(old),pack(new)
    test=pack(subset(old,list(range(8))),scope="earlier")
    for a,b in zip(test,(old_steps[j][:8,-1] for j in (2,0,1))):
        torch.testing.assert_close(a,b,atol=2e-5,rtol=1e-4)
    root=SHORT/str(seed)
    receipt=read_json(root/"receipt.json")
    return old,new,old_raw,new_raw,root,receipt,identity


def fold_data(record,seed):
    old,new,old_raw,new_raw,root,receipt,_=record
    for fold,g in enumerate(FOLDS):
        i,j=fold_arrays(old["rows"].to_dict("records"),g)
        n,_=fold_arrays(new["rows"].to_dict("records"),g)
        train=concatenate(old,new,i,n)
        held=subset(old,j)
        source_raw=tuple(torch.cat((a[i],b[n])) for a,b in zip(old_raw,new_raw))
        target_raw=tuple(x[j] for x in old_raw)
        assert set(train["rows"].file).isdisjoint(held["rows"].file)
        train_learned,held_learned=crossfit(train,held,source_raw,target_raw,root,receipt,fold)
        yield fold,j,train,held,source_raw[0],target_raw[0],train_learned,held_learned


def lead_risk(df,u,y,arm,fold,seed):
    result=[]
    mse=(u-y).square().mean((1,3,4)).cpu().numpy()
    for i,r in enumerate(df.itertuples(index=False)):
        for k,v in enumerate(mse[i],1):
            result.append(dict(file=r.file,group=r.group,rate=r.rate,boundary=r.boundary,mse=float(v),lead=k,
                               arm=arm,fold=fold,seed=seed))
    return result


def scale_fit(c,y,q,rates):
    delta=q-c
    by=[]
    for r in (1,2):
        i=rates.eq(r)
        num=((y[i]-c[i])*delta[i]).mean()
        den=delta[i].square().mean()
        by.append(float((num/den.clamp_min(1e-12)).clamp(0,1)))
    return by


def oracle(c,y,q):
    d=q-c
    n=(d*(y-c)).mean((1,2,3,4),keepdim=True)
    z=d.square().mean((1,2,3,4),keepdim=True)
    return c+d*(n/z.clamp_min(1e-12)).clamp(0,1)


def main(seed):
    source=issue_data(seed)
    records,coef=[],[]
    for fold,_,t,h,old_train,old_held,learned_train,learned_held in fold_data(source,seed):
        a,y=t["c"][:,:,:4],t["y"][:,:,:4]
        c,v=h["c"][:,:,:4],h["y"][:,:,:4]
        models={"published_V":c,"strict_history":h["h"][:,:,:4],
                "legacy_short":old_held,"learned_short":learned_held}
        tr=torch.as_tensor(t["rows"].rate.to_numpy(),device=c.device)
        ev=torch.as_tensor(h["rows"].rate.to_numpy(),device=c.device)
        for name,fit,held in (("legacy",old_train,old_held),("learned",learned_train,learned_held)):
            weights=scale_fit(a,y,fit,tr)
            coef.extend(dict(fold=fold,rate=r+1,arm=name,scale=w) for r,w in enumerate(weights))
            s=c.new_tensor(weights)[ev-1].view(-1,1,1,1,1)
            models[name+"_source_blend"]=c+s*(held-c)
            models[name+"_offline_oracle"]=oracle(c,v,held)
        for name,u in models.items():
            records.extend(lead_risk(h["rows"],u,v,name,fold,seed))
    dest=OUT/str(seed)
    dest.mkdir(parents=True,exist_ok=True)
    p=pd.DataFrame(records)
    p.to_csv(dest/"physical_short_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(coef).to_csv(dest/"coefficients.csv",index=False)
    q=p.groupby(["arm","file","rate"],as_index=False).mse.mean()
    r=q.groupby(["arm","rate"],as_index=False).mse.mean()
    r.to_csv(dest/"summary.csv",index=False)
    write(dest/"receipt.json",dict(code=sha_file(__file__),protocol=sha_file(ROOT/"BOUNDARY_PROTOCOL.md"),
        fit=sha_file(SHORT/str(seed)/"receipt.json"),inputs=source[-1],updates=0,new_native_denoises=0,
        new_confirmation_opened=0,products={f.name:sha_file(f) for f in dest.iterdir() if f.name!="receipt.json"}))
    print(r.pivot(index="arm",columns="rate",values="mse").round(8).to_string(),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed",type=int,default=42)
    main(cli.parse_args().seed)
