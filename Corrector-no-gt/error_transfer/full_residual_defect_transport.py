"""Transport the local dynamics defect of the issued trajectory from frame to frame."""
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .data import ROOT
from .full_residual_local_drivers import DEN, REGIONS, TAG as DRIVER_TAG, Target
from .full_residual_momentum import DT_OVER_DX
from .full_residual_prefix_law import LocalLaw, path, rollout
from .full_residual_smoother import Bank
from .full_residual_train import atomic_save
from wake_audit.evaluate import configure


TAG="full_residual_defect_transport"
KINDS=("forward","stationary","reverse","reset","instant")
DECAYS=(.65,.93)


def sampler(velocity,sign):
    n,c,t,h,w=velocity.shape
    # Pixel centres are exactly representable at the native 16 by 32 coarse resolution.
    y=(torch.arange(h,device=velocity.device,dtype=velocity.dtype)+.5)*(2/h)-1
    x=(torch.arange(w,device=velocity.device,dtype=velocity.dtype)+.5)*(2/w)-1
    yy,xx=torch.meshgrid(y,x,indexing="ij")
    points=torch.stack((xx,yy),-1)[None,None]
    factor=velocity.new_tensor([1/w,-1/h])*DT_OVER_DX
    return points-sign*velocity.permute(0,2,3,4,1)*factor


def directions(defect,p,kind,state):
    # Three signed velocity fields: current defect, recent memory and older memory.
    # The two decays apply per physical frame. Incoming state is zero outside the measured crop.
    if kind=="instant":
        return defect[:,None],None
    if state is None or kind=="reset":
        state=torch.zeros_like(defect[:,:,:1]).expand(-1,-1,2,-1,-1).transpose(1,2).contiguous()
    n,_,t,h,w=defect.shape
    grid=None if kind=="stationary" else sampler(p, -1 if kind=="reverse" else 1)
    decay=p.new_tensor(DECAYS)[None,:,None,None,None]
    seq=[]
    for i in range(t):
        if grid is not None:
            state=F.grid_sample(state.flatten(1,2),grid[:,i],align_corners=False,padding_mode="zeros").reshape(n,2,2,h,w)
        latest=defect[:,:,i]
        state=decay*state+latest[:,None]
        seq.append(torch.stack((latest,state[:,0]-latest,state[:,1]-state[:,0]),1))
    return torch.stack(seq,3),state


def query(model,state,h,p):
    full=torch.cat((h[:,:,-2:],p),2)
    prev,now=full[:,:,:-2],full[:,:,1:-1]
    delta=p-now
    if model is None:
        estimate=now-prev
    else:
        estimate=model.step(prev,now,state)
    return estimate-delta


def gram(dirs,target):
    # Channel mixing is fitted within each streamwise region.
    mats=[]
    field=torch.cat((dirs.flatten(1,2),target),1)
    for a,b in REGIONS.values():
        z=field[...,a:b].double()
        mean=z.mean(2,keepdim=True)
        pieces=[]
        for q in (mean,z-mean):
            flat=q.flatten(2)
            pieces.append(flat@flat.mT/(q.size(2)*16*32*2))
        mats.append(torch.stack(pieces,1))
    return torch.stack(mats,1)


def solve(m):
    d=m.diagonal()[:-2].clamp_min(1e-20)
    return torch.linalg.solve(m[:-2,:-2]+(.08*d+.001*d.mean()).diag(),m[:-2,-2:])


def measure(bank,seed,models):
    fit=bank.fit[bank.fit.origin_seed==seed]
    held=bank.held[bank.held.origin_seed==seed]
    rows=[]; allgrams={}; driverrows=[]
    grid=Target()
    old=torch.load(ROOT/"weights"/f"{DRIVER_TAG}_s{seed}.pt",map_location="cuda")["readouts"]
    w_driver=old[False,"last_two",("middle","down"),"signed"]
    for role,table in (("fit",fit),("held",held)):
        for _,part in table.groupby("file"):
            part=part.sort_values("origin")
            idx=torch.tensor(part.index.values,device="cuda")
            x=bank.issued[idx,0]
            states={name:(net.initialize(x) if net is not None else None) for name,net in models.items()}
            memory={}
            for j in range(10):
                h,p,b,y=bank.issued[idx,j],bank.issued[idx,j+1],bank.raw[idx,j+1],bank.truth[idx,j+1]
                err=y-p
                mse=bank.mse[idx,j]
                base=(grid.design(h,p,b)@old[j==0,"base"]).double()
                late=grid.project(err[:,:,10:]).double()-base
                for name,net in models.items():
                    defect=query(net,states[name],h,p)
                    for kind in KINDS:
                        key=name,kind
                        dirs,memory[key]=directions(defect,p,kind,memory.get(key))
                        allgrams.setdefault(key,[]).append(gram(dirs,err).cpu())
                    if net is None:
                        continue
                    actual=y[:,:,9:10]-y[:,:,8:9]
                    published=p[:,:,9:10]-p[:,:,8:9]
                    cues={"issued":defect[:,:,9:10]+published,"native":query(net,states[name],h,b)[:,:,9:10]+b[:,:,9:10]-b[:,:,8:9],
                          "measured_pair":net.step(y[:,:,7:8],y[:,:,8:9],states[name]),"measured":actual}
                    initial_horizon=rollout(net,states[name],h[:,:,-2:],10)
                    cues["from_history"]=initial_horizon[:,:,9:10]-initial_horizon[:,:,8:9]
                    # The calibrated known term uses the identical issued early difference.
                    def message(v):
                        return (-grid.local(v)[:,1:].flatten(1).float()/2**.5@w_driver).double()
                    issued=message(published)
                    for cue,delta in cues.items():
                        estimated=message(delta)
                        z=torch.stack((-issued,estimated,late),1)
                        g=(z@z.mT/DEN).cpu().numpy()
                        for i,r in enumerate(part.itertuples()):
                            item=dict(role=role,file=r.file,condition=r.condition,origin=r.origin,window=j+1,
                                      model=name,cue=cue,mse=float(mse[i]))
                            item.update({f"g{a}{b}":g[i,a,b] for a in range(3) for b in range(a,3)})
                            driverrows.append(item)
                rows.extend(dict(role=role,file=r.file,condition=r.condition,origin=r.origin,window=j+1,
                                 mse=float(m)) for r,m in zip(part.itertuples(),mse))
    return pd.DataFrame(rows),{k:torch.cat(v) for k,v in allgrams.items()},pd.DataFrame(driverrows)


def gain_summary(d,keys):
    vals=["gain","mean_gain","wave_gain","mse"]
    tables=[]
    for label,q in (("W1",d[d.window==1]),("21-200",d[d.window>=2]),("W2",d[d.window==2]),
                    ("W5",d[d.window==5]),("161-200",d[d.window>=9])):
        re=q.groupby(keys+["condition","file"])[vals].mean().groupby(keys+["condition"]).mean()
        eq=re.groupby(keys).mean().assign(condition="equal_Re").set_index("condition",append=True)
        s=pd.concat((re,eq)).reset_index()
        for k in vals[:-1]:s[k+"_pct"]=100*s[k]/s.mse
        tables.append(s.assign(period=label))
    return pd.concat(tables,ignore_index=True)


def fit(table,stats):
    scores=[];weights={}
    for (model,kind),g in stats.items():
        for stage,part in table.groupby(table.window.clip(upper=3)):
            tr=part[part.role=="fit"]
            w=1/(tr.groupby("condition").file.transform("nunique")*tr.groupby("file").file.transform("size"))
            avg=(g[tr.index]*torch.tensor(w.values)[:,None,None,None,None]).sum(0).sum(1)
            coeff=torch.stack([solve(m) for m in avg])
            weights[model,kind,stage]=coeff.float()
            m=g[part.index]
            xy=2*torch.einsum("brlvc,rvc->bl",m[:,:,:,:-2,-2:],coeff)
            xx=torch.einsum("rvc,brlvw,rwc->bl",coeff,m[:,:,:,:-2,:-2],coeff)
            delta=xy-xx
            scores.append(part.assign(model=model,kind=kind,gain=delta.sum(1).numpy(),mean_gain=delta[:,0].numpy(),
                                      wave_gain=delta[:,1].numpy()))
    d=pd.concat(scores,ignore_index=True)
    return d,gain_summary(d,["role","model","kind"]),weights


def driver_scores(d):
    from .full_residual_smoother_scores import calibrated
    scores=[];weights={}
    for key,part in d.groupby(["model","cue",d.window.clip(upper=3)]):
        g=np.empty((len(part),3,3))
        for a in range(3):
            for b in range(a,3):g[:,a,b]=g[:,b,a]=part[f"g{a}{b}"]
        tr=part[part.role=="fit"]
        wt=1/(tr.groupby("condition").file.transform("nunique")*tr.groupby("file").file.transform("size"))
        before,after=calibrated(np.average(g[part.role=="fit"],axis=0,weights=wt))
        def benefit(v):
            return 2*g[:,:-1,-1]@v-np.einsum("i,nij,j->n",v,g[:,:-1,:-1],v)
        extra=benefit(after)-benefit(before)
        scores.append(part.assign(gain=extra,mean_gain=0.,wave_gain=extra))
        weights[key]=(before,after)
    raw=pd.concat(scores,ignore_index=True)
    return raw,gain_summary(raw,["role","model","cue"]),weights


def load_law(mode,seed):
    net=LocalLaw(mode).cuda().eval()
    net.load_state_dict(torch.load(path(mode,seed),map_location="cuda")["model"])
    return net


def audit():
    torch.manual_seed(416)
    p=torch.zeros(2,2,20,16,32,device="cuda")
    x=torch.randn_like(p)
    full,_=directions(x,p,"forward",None)
    base,_=directions(x,p,"stationary",None)
    assert (full-base).abs().max()<.00015
    early,last=directions(x[:,:,:7],p[:,:,:7],"forward",None)
    rest,_=directions(x[:,:,7:],p[:,:,7:],"forward",last)
    assert torch.equal(full,torch.cat((early,rest),3))
    modified=x.clone();modified[:,:,12:]+=7
    q,_=directions(modified,p,"forward",None)
    assert torch.equal(q[:,:,:,:12],full[:,:,:,:12])


@torch.inference_mode()
def main(seeds):
    audit();bank=Bank()
    for seed in seeds:
        models={mode:load_law(mode,seed) for mode in ("adapt","context")}
        models["persistence"]=None
        table,moments,desc=measure(bank,seed,models)
        d,s,w=fit(table,moments)
        raw,ss,scalar=driver_scores(desc)
        tag=f"{TAG}_s{seed}";root=ROOT/"results"
        for frame,name in ((d,"records.csv.gz"),(s,"summary.csv"),(raw,"driver.csv.gz"),(ss,"driver_summary.csv")):
            frame.to_csv(root/(tag+"_"+name),index=False)
        atomic_save(dict(weights=w,driver=scalar,decays=DECAYS),ROOT/"weights"/(tag+".pt"))
        print(seed,s.query('role=="held" and condition=="equal_Re" and period=="21-200"').pivot(
              index="kind",columns="model",values="gain_pct").round(3).to_string(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--seeds",nargs="+",type=int,default=[42,7]);args=p.parse_args()
    configure("cuda");main(args.seeds)
