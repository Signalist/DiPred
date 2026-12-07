"""Learn confidence in a released free correction and an independent orthogonal residual."""
import argparse

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from acquire import CACHE
from acquire_poitiers import sha_file,write
from episode_data import Support
from excitation_data import LOAD_FIELDS,ROOT,catalog,indices,partition
from fit_excitation_coverage import OUT as COVERAGE,STEPS,extended,pick,prep
from fit_excitation_time_factor import REPLAY,load_endpoints
from fit_fixed_coverage_state import OUT as STATE,build_cases
from fit_numerical import terms
from fit_operator import predict as direct_predict,restore as direct_restore
from fit_signed_state import inputs,readouts,schedule
from regime_data import SCALE,cue_pack,moments,normalize,panel,spread,tiled
from ridge_data import FOLDS,fold_arrays
from run_innovations import read_json
from score_external import GZIP

OUT=ROOT/"orthogonal"
ARMS=("amplitude_only","orthogonal_power","orthogonal_signed","orthogonal_mismatch")


class ConfidenceHead(nn.Module):
    def __init__(self,channels):
        super().__init__()
        self.encoder=nn.Sequential(nn.Conv3d(channels,24,1),nn.SiLU(),nn.Conv3d(24,24,3,padding=1),nn.SiLU())
        self.gain=nn.Conv3d(24,1,1)
        self.field=nn.Conv3d(24,2,1)
        for p in (self.gain,self.field):
            nn.init.zeros_(p.weight)
            nn.init.zeros_(p.bias)

    def forward(self,cues,direction,axis,mode):
        z=self.encoder(cues)
        factor=self.gain(z).tanh()
        calibrated=direction*spread(factor)
        raw=SCALE*F.interpolate(self.field(z),size=(20,32,64),mode="trilinear",align_corners=True)
        independent=raw-axis*spread(moments(raw,axis))
        if mode=="amplitude_only":
            delta=calibrated
        else:
            delta=calibrated+independent
        return delta,factor,independent


def build_inputs(p,ii,a,mode):
    d=a-p["c"][ii]
    amp,u=normalize(d)
    style={"orthogonal_signed":"signed","orthogonal_mismatch":"mismatch"}.get(mode,"power")
    q=cue_pack(p["fixed"][ii],tuple(t[ii] for t in p["extras"]),style)
    signal=torch.cat((q,(amp/SCALE).asinh(),(tiled(d)/SCALE).asinh()),dim=1)
    return signal,d,u


@torch.no_grad()
def anchors(tr,fold,base,state,identity):
    mapping=build_cases((tr,))
    held_prediction=torch.empty_like(tr["c"])
    record=read_json(state/"receipt.json")
    for fit_part in (0,1):
        visible=np.flatnonzero(tr["rows"].group.map(mapping).to_numpy()!=fit_part).tolist()
        key=f"{fold}/crossfit/inner{fit_part}"
        folder=state/key
        assert sha_file(folder/"receipt.json")==record["inner"][key]
        model=direct_restore(folder,STEPS[-1],False)
        held_prediction[visible]=direct_predict(model,tr,visible,"solve_blank").cuda()
    assert held_prediction.isfinite().all()
    key=f"{fold}/broad_field_blank"
    folder=base/key
    assert sha_file(folder/"receipt.json")==identity["fits"][key]
    return held_prediction,direct_restore(folder,STEPS[-1],False)


def train(q,base,y,order,arm,folder,stamp,seed):
    folder.mkdir(parents=True,exist_ok=True)
    note=folder/"receipt.json"
    if note.exists():
        v=read_json(note)
        assert v["definition"]==stamp and read_json(folder/"order.json")==order
        assert all(sha_file(folder/k)==h for k,h in v["products"].items())
        return
    torch.manual_seed(seed)
    model=ConfidenceHead(q[0].shape[1]).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.00075,weight_decay=.001)
    logs=[]
    for step,idx in enumerate(order,1):
        delta,g,z=model(*(x[idx] for x in q),arm)
        yhat=base[idx]+delta
        if step==1:
            assert torch.equal(yhat,base[idx])
        mse=((yhat-y[idx])/SCALE).square()
        opt.zero_grad(set_to_none=True)
        mse.mean().backward()
        grad=nn.utils.clip_grad_norm_(model.parameters(),1.)
        input_grad=model.encoder[0].weight.grad.norm()
        if step==2:
            assert input_grad.item()>0
        if step in (2,160,480):
            assert float(moments(z,q[2][idx]).abs().max())<1.5e-6
        opt.step()
        quantities=(mse.mean(),mse[:,:,:1].mean(),mse[:,:,:5].mean(),mse[:,:,-5:].mean(),delta.square().mean(),grad,
                    g.square().mean(),z.square().mean(),input_grad)
        logs.append([step,*torch.stack(quantities).detach().cpu().tolist()])
        if step in STEPS:
            torch.save(model.state_dict(),folder/f"step{step}.pt")
    assert np.isfinite(logs).all()
    pd.DataFrame(logs,columns=["step","mse","first","early5","late5","energy","grad","gain_power","orthogonal_energy","input_grad"]
                 ).to_csv(folder/"train.csv",index=False)
    write(folder/"order.json",order)
    write(note,dict(definition=stamp,updates=len(logs),parameters=sum(p.numel() for p in model.parameters()),
        products={p.name:sha_file(p) for p in folder.iterdir() if p!=note}))


def restore(folder,channels,s):
    f=folder/f"step{s}.pt"
    assert sha_file(f)==read_json(folder/"receipt.json")["products"][f.name]
    net=ConfidenceHead(channels).cuda().eval()
    net.load_state_dict(torch.load(f,map_location="cpu",weights_only=True))
    return net


def scale(e,d):
    product=(e*d).mean((1,2,3,4),keepdim=True)
    energy=d.square().mean((1,2,3,4),keepdim=True)
    return (product/energy.clamp_min(1e-12)).clamp(-1,1)


@torch.inference_mode()
def scored_outputs(p,ii,center,ordinary):
    v=p["c"][ii]
    d=center-v
    e=p["y"][ii]-v
    rates=torch.as_tensor(p["rows"].iloc[ii].rate.to_numpy(),device=v.device)
    beta=v.new_tensor(ordinary)[rates-1].view(-1,1,1,1,1)
    best=torch.cat(
        [z+q*scale(a,q) for z,a,q in zip(v.split(4,2),e.split(4,2),d.split(4,2))],dim=2)
    return {"frozen_broad_field":center,"source_rate_gain":v+beta*d,"oracle_window":v+d*scale(e,d),"oracle_block":best}


def run(seed):
    pg,fg,identity=prep()
    old,narrow,broad=pg
    endpoints,replay=load_endpoints()
    endpoint_x=torch.load(CACHE/read_json(REPLAY/"issue.json")["file"],map_location="cpu",weights_only=False)["x"]
    end_panel=panel(dict(x=endpoint_x,y=endpoints["y"],refs=endpoints["refs"],rows=endpoints["rows"].to_dict("records")),Support())
    pools=extended(narrow,broad,LOAD_FIELDS,("basis","extras"))
    raw=extended(fg[1],fg[2],("c","y"),("features",))
    cases=[("original_endpoints",old,fg[0]),("original_middle",narrow,fg[1]),("broader_middle",broad,fg[2]),
           ("broader_endpoints",end_panel,endpoints)]
    base=COVERAGE/str(seed)
    state=STATE/str(seed)
    identity_base=read_json(base/"receipt.json")
    names=catalog()
    dest=OUT/str(seed)
    dest.mkdir(parents=True,exist_ok=True)
    definition=dest/"definition.json"
    config=dict(code=sha_file(__file__),data=identity,replay=replay,protocol=sha_file(ROOT/"ORTHOGONAL_PROTOCOL.md"),
        base=sha_file(base/"receipt.json"),inner=sha_file(state/"receipt.json"),seed=seed,arms=list(ARMS),steps=list(STEPS))
    if definition.exists():
        assert read_json(definition)==config
    else:
        write(definition,config)
    reports,diagnosis,coefs,runs=[],[],[],{}
    for fold,g in enumerate(FOLDS):
        selection=partition(names,g)
        ii,table=indices(pools["rows"],selection,1)
        source=pick(pools,ii,table,LOAD_FIELDS,("basis","extras"))
        cross,fields=anchors(pick(raw,ii,table,("c","y"),("features",)),fold,base,state,identity_base)
        v=source["c"]
        change=cross-v
        e=source["y"]-v
        r=torch.as_tensor(table.rate.to_numpy(),device=v.device)
        a=[]
        for rate in (1,2):
            u=r.eq(rate)
            b=float(((change[u]*e[u]).mean()/change[u].square().mean().clamp_min(1e-12)).clamp(-1,1))
            coefs.append(dict(fold=fold,rate=rate,gain=b))
            a.append(b)
        tests=[]
        for scope,p,encoded in cases:
            _,j=fold_arrays(p["rows"].to_dict("records"),g)
            meta=inputs(p,j)
            assert not set(table.actual_file)&set(p["rows"].iloc[j].file)
            center=direct_predict(fields,encoded,j,"solve_blank").cuda()
            tests.append((scope,p,j,meta,center))
            for name,pred in p["refs"].items():
                reports.extend(dict(z,scope=scope) for z in readouts(meta,pred[j],name,0,seed,"numerical",fold))
            for name,pred in scored_outputs(p,j,center,a).items():
                at=0 if name=="frozen_broad_field" else STEPS[-1]
                reports.extend(dict(z,scope=scope) for z in readouts(meta,pred,name,at,seed,"numerical",fold))
                if at>0:
                    diagnosis.extend(dict(z,scope=scope) for z in terms(meta,p["c"][j].cpu(),pred.cpu(),name,at,seed,fold))
        order=schedule(source,list(range(len(ii))),seed+fold)
        for arm in ARMS:
            folder=dest/str(fold)/arm
            q=build_inputs(source,list(range(len(ii))),cross,arm)
            train(q,v,source["y"],order,arm,folder,sha_file(definition),seed)
            runs[f"{fold}/{arm}"]=sha_file(folder/"receipt.json")
            for step in STEPS:
                net=restore(folder,q[0].shape[1],step)
                for scope,p,j,meta,center in tests:
                    obs=build_inputs(p,j,center,arm)
                    with torch.inference_mode():
                        delta=net(*obs,arm)[0]
                        y=(p["c"][j]+delta).cpu()
                    reports.extend(dict(z,scope=scope) for z in readouts(meta,y,arm,step,seed,"numerical",fold))
                    diagnosis.extend(dict(z,scope=scope) for z in terms(meta,p["c"][j].cpu(),y,arm,step,seed,fold))
            print(seed,fold,arm,"confidence and free field trained",flush=True)
    p=pd.DataFrame(reports)
    k=["file","scope","boundary","rate","arm","checkpoint"]
    assert not p.duplicated(k+["lead"]).any() and p.groupby(k).lead.nunique().eq(20).all()
    p=p.assign(first=p.mse.where(p.lead.eq(1)),early5=p.mse.where(p.lead.le(5)),late5=p.mse.where(p.lead.ge(16)))
    p.to_csv(dest/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(diagnosis).to_csv(dest/"signed_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(coefs).to_csv(dest/"fit_gain.csv",index=False)
    write(dest/"receipt.json",dict(definition=sha_file(definition),fits=runs,updates=len(runs)*STEPS[-1],
        new_native_denoises=0,new_confirmation_opened=0,
        products={p.name:sha_file(p) for p in dest.iterdir() if p.is_file() and p.name!="receipt.json"}))


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--seed",type=int,default=42)
    run(a.parse_args().seed)
