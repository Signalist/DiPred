"""Measure and learn orthogonal stationary and dynamic adjustments after frozen ridge."""
import argparse
import json
import hashlib
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from operating_data import (HERE,TRAIN,VALID,DEPOT,Components,stream,bundle,source_id,file_hash,forecast_cues,
                            windows,dynamic,span_projection,oracle,metric_vector,moments,device,COMMON)
from fit_operating import KEYS,STRATUM,meta,risk,sampling
from score_operating import data_rows

ROOT = HERE / "ridge"
ARMS = ("split_signed","split_unsigned","split_history","shared")
DIRECTIONS = ("native","history","shifted","observed_tangent")

def splits(parts,actions,center):
    ds={}
    for part in ("stationary","dynamic"):
        def project(x):
            return x.mean(2,keepdim=True) if part=="stationary" else dynamic(x)
        basis=torch.stack([windows(project(p)) for p in parts],-1)
        jumps=torch.stack([windows(project(p)) for p in actions],-1)
        residual=span_projection(basis,jumps)
        for i,k in enumerate(DIRECTIONS):
            if part=="stationary":
                d=residual[...,i].reshape(len(center),2,1,32,64).expand_as(center)
                ds[k]=[d.float()]
            else:
                d=residual[...,i].reshape_as(center)
                ds[k].append(d.float())
    return ds

class RidgeParts(Components):
    def __init__(self):
        super().__init__(diagnostics=True)

    def causal_parts(self,x,z,native):
        center = self.mix["ridge"].from_fields(x,z)
        history = self.hist.from_fields(x,z)
        alternate = self.aux.transition(x,20)
        d = native-center
        time = torch.arange(1,21,device=x.device,dtype=x.dtype)[None,None,:,None,None]
        trend = x[:,:,-1:] + time*((x[:,:,-1:]-x[:,:,-5:-4])/4)
        basis = [z[:,:,i]-center for i in range(z.shape[2])] + [history-center]
        dirs=splits(basis,(d,alternate-center,d.roll((8,16),(-2,-1)),trend-center),center)
        f=forecast_cues(x,center,native,dirs["native"][0]+dirs["native"][1])
        hist=forecast_cues(x,center,alternate,dirs["history"][0]+dirs["history"][1])
        unsigned=torch.cat((f[:,:COMMON],f[:,COMMON:].abs()),-1)
        return center,dirs,torch.stack((f,unsigned,hist,f),1),history

    def rows(self,x,z,native,y,full):
        r,ds,f,h=self.causal_parts(x,z,native)
        e=y-r
        tensors={}
        for k in ("native","history"):
            s,d=ds[k]
            sta=moments(e,s)
            dyn=moments(e,d)
            cross=(sta[:,1]+dyn[:,1]-metric_vector(s-d))*.5
            tensors[k]=torch.stack((sta[:,0],sta[:,1],dyn[:,1],sta[:,2],dyn[:,2],cross),1)
            assert (s*d).flatten(1).mean(1).abs().max()<1e-8
            c1,c2=.21,-.38
            pred=forward_mse(tensors[k],e.new_tensor([[c1,c2]]).expand(len(x),-1))
            assert torch.allclose(pred,metric_vector(y-(r+c1*s+c2*d)),rtol=1e-4,atol=7e-8)
        m=torch.stack([tensors[k] for k in ("native","native","history","native")],1)
        if not full:
            return dict(cues=f,moments=m)
        align=[]
        for k in DIRECTIONS:
            sta,dyn=ds[k]
            a=oracle(windows(e),windows(sta))
            b=oracle(windows(e),windows(dyn))
            align.append(torch.stack((a,b),1))
        return dict(cues=f,moments=m,oracles=torch.stack(align,1),history_ref=metric_vector(y-h))

def forward_mse(t,c):
    growth=(None,)*(t.ndim-2)
    s=c[:,0][(slice(None),)+growth]
    a=c[:,1][(slice(None),)+growth]
    b,g1,g2,ip1,ip2,cross=t.unbind(1)
    return b+s.square()*g1+a.square()*g2-2*s*ip1-2*a*ip2+2*s*a*cross

@torch.inference_mode()
def prepare(role):
    ROOT.mkdir(exist_ok=True)
    identity=dict(source=source_id(role),code=file_hash(Path(__file__)),
                  data=file_hash(HERE/"operating_data.py"),
                  frozen_ridge=file_hash(HERE.parent/"reverse_review/expanded_ridge.pt"),
                  fixed_members=file_hash(HERE/f"{role}_identity.json"))
    q=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:18]
    target=DEPOT/f"ridge_{role}_{q}.pt"
    if target.exists():
        d=torch.load(target,map_location="cpu")
        assert d["id"]==identity
        return d
    orig=bundle(role)
    x,z,y=orig["data"]
    assert orig["source"]==identity["source"]
    i=0
    entries=[]
    device()
    p=RidgeParts()
    for raw,rs in stream(role):
        j=i+len(rs)
        i0=slice(i,j)
        assert torch.equal(x[i0],raw["x"]) and torch.equal(y[i0],raw["y"])
        for start in range(0,len(rs),8):
            k=slice(i+start,min(j,i+start+8))
            k2=slice(start,start+8)
            rows=p.rows(*[a.cuda() for a in (x[k],z[k],raw["b"][k2],y[k])], full=role in VALID)
            entries.append({k:d.cpu() for k,d in rows.items()})
        i=j
    assert i==len(orig["rows"])
    ready=dict(id=identity,meta=orig["rows"],**{k:torch.cat([e[k] for e in entries]) for k in entries[0]})
    tmp=target.with_suffix(".part")
    torch.save(ready,tmp);tmp.replace(target)
    (ROOT/f"{role}_identity.json").write_text(json.dumps(dict(identity=identity,sha=file_hash(target),windows=i),indent=2)+"\n")
    print(role,i,flush=True)
    return ready

class ReadoutTwo(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.arm=arm
        self.net=nn.Sequential(nn.Linear(16,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU(),nn.Linear(32,2))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self,x):
        c=self.net(x).tanh()
        return c.mean(1,keepdim=True).expand_as(c) if self.arm=="shared" else c

def summarize(data,va,xall,m,refs):
    score={key:value for key,value in refs.items()}
    ref_only=pd.read_csv(HERE/"physical_leads.csv.gz")
    old=ref_only[ref_only.arm.isin(["native","logit","fforma6","empirical","strong_direct"])]
    raw=data_rows(score.keys(),score,va)
    raw=pd.concat((raw,old),ignore_index=True)
    raw.to_csv(ROOT/"physical_leads.csv.gz",index=False)
    cols=["mse","dynamic","mean_field","lag1","lag4"]
    key=STRATUM+["arm","file"]
    f=raw.groupby(key)[cols].mean()
    for k,marker in (("first",raw.lead==1),("early5",raw.lead<=5),("late5",raw.lead>=16)):
        f[k]=raw[marker].groupby(key).mse.mean()
    f.to_csv(ROOT/"files.csv.gz")
    f.groupby(level=STRATUM+["arm"]).mean().to_csv(ROOT/"domains.csv")
    oracles=torch.cat([data[r]["oracles"] for r in VALID]).numpy()
    terms=("energy","alignment","unit_utility","oracle","negative_oracle")
    charts=[]
    base=score["ridge"][:,0].mean(1)
    for i,name in enumerate(DIRECTIONS):
        a=va[KEYS].assign(direction=name,base=base)
        for part,j in (("stationary",0),("dynamic",1)):
            for n,metric in enumerate(terms):
                a[f"{part}_{metric}"]=oracles[:,i,j,n]
        charts.append(a)
    z=pd.concat(charts,ignore_index=True)
    z.to_csv(ROOT/"oracles.csv.gz",index=False)
    m=[c for c in z if c not in KEYS+["direction"]]
    tab=z.groupby(STRATUM+["direction","file"])[m].mean().groupby(level=STRATUM+["direction"]).mean()
    tab["potential_total_pct"]=100*(tab.stationary_oracle+tab.dynamic_oracle)/tab.base
    tab["dynamic_pct"]=100*tab.dynamic_oracle/tab.base
    tab.to_csv(ROOT/"oracle_domains.csv")

def fit(budget=900):
    data={r:prepare(r) for r in TRAIN+VALID}
    train=meta(TRAIN,data);va=meta(VALID,data)
    keep=np.array([(d,g) not in set(zip(va.domain,va.condition)) for d,g in zip(train.domain,train.condition)])
    train=train[keep].reset_index(drop=True)
    assert len(train)==2003
    def make(roles,k):
        return torch.cat([data[r][k] for r in roles]).cuda()
    x=make(TRAIN,"cues")[keep];m=make(TRAIN,"moments")[keep]
    v=make(VALID,"cues");n=make(VALID,"moments")
    h=make(VALID,"history_ref")
    base=m[:,0,0,0].mean(-1).cpu().numpy()
    p,sc=sampling(train,base)
    sc=torch.as_tensor(sc,device="cuda",dtype=torch.float32)
    base_eval=n[:,0,0,0].mean(-1).cpu().numpy()
    score=dict(ridge=n[:,0,0].cpu().numpy(), history_center=h.cpu().numpy())
    status={}
    for j,arm in enumerate(ARMS):
        torch.manual_seed(42)
        seed=np.random.default_rng(42)
        net=ReadoutTwo(arm).cuda()
        tr=x[:,j];valid=v[:,j]
        mu=tr.mean(0);sd=tr.std(0,unbiased=False).clamp_min(1e-4)
        tr=((tr-mu)/sd).clamp(-8,8);valid=((valid-mu)/sd).clamp(-8,8)
        opt=torch.optim.AdamW(net.parameters(),lr=.001)
        full=m[:,j,:,0].mean(-1)
        loss=n[:,j,:,0].mean(-1)
        best=math.inf
        logs=[]
        for step in range(budget+1):
            rec=dict(step=step)
            if step%150==0 or step==budget:
                with torch.no_grad():
                    c=net(valid)
                    val=forward_mse(loss,c).cpu().numpy()
                    now=risk(val,base_eval,va)
                    rec["criterion"]=now
                    if step==0:
                        assert np.allclose(val,base_eval,rtol=0,atol=0)
                    if now<best:
                        best=now
                        score[arm]=forward_mse(n[:,j],c).cpu().numpy()
                        path=ROOT/f"{arm}_42_{budget}.pt"
                        torch.save(dict(model=net.state_dict(),step=step,arm=arm,budget=budget,seed=42,
                                        mean=mu.cpu(),std=sd.cpu(),criterion=best),path)
                        status[arm]=dict(criterion=best,step=step,sha=file_hash(path))
            if step<budget:
                idx=seed.choice(len(train),size=24,p=p)
                c=net(tr[idx])
                point=forward_mse(full[idx],c)
                obj=(point/sc[idx]).mean()
                opt.zero_grad();obj.backward()
                grad=float(net.net[0].weight.grad.norm())
                if step==1:
                    assert grad>0
                clip=float(nn.utils.clip_grad_norm_(net.parameters(),3))
                opt.param_groups[0]["lr"]=.001 if step<budget*2/3 else .00025
                opt.step()
                dense=forward_mse(m[idx,j],c)
                rec.update(loss=float(point.mean()),optimizer_loss=float(obj),hidden_grad=grad,grad=clip,
                           early5=float(dense[:,0,:5].mean()),late5=float(dense[:,0,-5:].mean()),
                           variance=float(c.var(unbiased=False)),energy=float((c.square()*full[idx,1:3]).sum(1).mean()))
            logs.append(rec)
        pd.DataFrame(logs).to_csv(ROOT/f"{arm}_training_curve.csv",index=False)
        print(arm,status[arm],flush=True)
    summarize(data,va,v,n,score)
    identity=dict(models=status,training_windows=len(train),validation_windows=len(va),budget=budget,
                  params=sum(b.numel() for b in net.parameters()),batch=24,seed=42,
                  identities={r:file_hash(ROOT/f"{r}_identity.json") for r in data})
    (ROOT/"fit_identity.json").write_text(json.dumps(identity,indent=2)+"\n")

if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--budget",type=int,default=900)
    args=a.parse_args()
    fit(args.budget)
