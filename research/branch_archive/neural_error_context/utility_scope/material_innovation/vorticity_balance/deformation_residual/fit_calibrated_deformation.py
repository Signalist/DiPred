"""Learn continuous displacement on an issued history field at the calibrated motion point."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from acquire_poitiers import sha_file,write
from audit_deformation import anomaly,derivative
from calibrated_centers import calibrated_panels
from deformation_data import ROOT
from fit_coverage import STEPS,records
from ridge_data import SCALE
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

OUT=ROOT/"deformation_fit"
SPEC=ROOT/"deformation_definition.json"
ARMS=("native_warp","history_query","linear_tangent","free_field","strict_history")


def normalized_grid(field):
    _,_,t,y,x=field.shape
    along=[torch.linspace(-1,1,n,dtype=field.dtype,device=field.device) for n in (t,y,x)]
    gz,gy,gx=torch.meshgrid(*along,indexing="ij")
    return torch.stack((gx,gy,gz),dim=-1).unsqueeze(0).expand(len(field),-1,-1,-1,-1)


def deform(h,offset):
    grid=normalized_grid(h)
    fy,ft=offset.unbind(1)
    disp=torch.stack((torch.zeros_like(fy),fy*(2/(h.size(3)-1)),ft*(2/(h.size(2)-1))),dim=-1)
    neutral=F.grid_sample(h,grid,mode="bilinear",padding_mode="border",align_corners=True)
    return F.grid_sample(h,grid+disp,mode="bilinear",padding_mode="border",align_corners=True)-neutral


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.obs=nn.Conv2d(40,12,3,padding=1)
        self.issue=nn.Conv3d(16,16,3,padding=1)
        self.fuse=nn.Conv3d(28,16,3,padding=1)
        self.dense=nn.Conv3d(16,16,(1,3,3),padding=(0,1,1))
        self.offset=nn.Conv3d(16,2,1)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)

    def forward(self,x,base,b,h,r,arm):
        history=F.avg_pool2d(x.flatten(1,2),4)/SCALE
        observed=F.silu(self.obs(history.asinh())).unsqueeze(2).expand(-1,-1,20,-1,-1)
        last=x[:,:,-1:]
        vertical=derivative(h,3)
        temporal=derivative(h,2)
        fields=[base-last,h-base,b-h,derivative(b-h,2),derivative(base,2),vertical,temporal]
        dims=(len(x),1,20,8,16)
        lead=(torch.arange(1,21,device=x.device,dtype=x.dtype)/20).view(1,1,20,1,1).expand(dims)
        rate=r[:,None,None,None,None].to(x).expand(dims)
        query=(F.avg_pool3d(torch.cat(fields,1),(1,4,4))/SCALE).asinh()
        q=F.silu(self.issue(torch.cat((query,lead,rate),1)))
        local=F.silu(self.fuse(torch.cat((q,observed),1)))
        motion=self.offset(F.silu(self.dense(local)))
        dense=F.interpolate(motion,size=(20,32,64),mode="trilinear",align_corners=True)
        if arm=="free_field":
            update=dense*SCALE
        elif arm=="linear_tangent":
            uy,ut=dense.tanh().split(1,dim=1)
            update=uy*vertical+ut*temporal
        else:
            update=deform(h,dense.tanh())
        return anomaly(update),dense


def choose(data,t,arm,ids):
    ref=data["refs"]
    base=ref["fixed_H"][ids] if arm=="strict_history" else data["calibrated"][0,ids]
    hist=ref["fixed_H"][ids]
    b=hist if arm in ("history_query","strict_history") else ref["native"][ids]
    rate=torch.tensor(t.iloc[ids].rate.to_list(),device="cuda")
    return data["x"][ids].cuda(),base.cuda(),b.cuda(),hist.cuda(),rate,arm


def schedule(t,seed):
    rng=np.random.default_rng(seed)
    pairs={}
    for file,q in t.groupby("file"):
        pairs[file]=[t0.sort_values("rate").index.tolist() for _,t0 in q.groupby("boundary")]
        assert all(tuple(t.loc[i,"rate"])==(1,2) for i in pairs[file])
    order=[]
    for _ in range(STEPS[-1]):
        names=rng.choice(sorted(pairs),4,replace=False)
        order.append([i for name in names for i in pairs[name][rng.integers(len(pairs[name]))]])
    return order


def learn(data,t,order,arm,folder):
    folder.mkdir(exist_ok=True,parents=True)
    receipt=folder/"receipt.json"
    if receipt.exists():
        old=read_json(receipt)
        assert old["definition"]==sha_file(SPEC) and read_json(folder/"order.json")==order
        assert all(sha_file(folder/k)==v for k,v in old["products"].items())
        return 0
    torch.manual_seed(42)
    m=Head().cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=.0008,weight_decay=.0001)
    rows=[]
    for step,ids in enumerate(order,1):
        values=choose(data,t,arm,ids)
        d,offset=m(*values)
        if step==1:
            assert not d.count_nonzero()
        e=((values[1]+d-data["y"][ids].cuda())/SCALE).square()
        opt.zero_grad(set_to_none=True)
        e.mean().backward()
        g=torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
        if step==2:
            assert m.obs.weight.grad.norm()>0 and m.issue.weight.grad.norm()>0
        opt.step()
        rows.append([float(x) for x in (step,e.mean(),e[:,:,:1].mean(),e[:,:,:5].mean(),e[:,:,-5:].mean(),g,
                                        offset.var(),d.square().mean(),m.issue.weight.grad.norm())])
        if step in STEPS:
            torch.save(m.state_dict(),folder/f"step{step}.pt")
    assert np.isfinite(rows).all()
    pd.DataFrame(rows,columns=["step","scaled_mse","first","early5","late5","gradient","displacement_variance","increment_energy",
                                "issue_gradient"]).to_csv(folder/"train.csv",index=False)
    write(folder/"order.json",order)
    write(receipt,dict(definition=sha_file(SPEC),updates=len(order),parameters=sum(p.numel() for p in m.parameters()),
                       products={g.name:sha_file(g) for g in folder.iterdir() if g.name!="receipt.json"}))
    return len(order)


def restore(folder,step):
    r=read_json(folder/"receipt.json")
    weights=folder/f"step{step}.pt"
    assert r["definition"]==sha_file(SPEC) and r["products"][weights.name]==sha_file(weights)
    m=Head().cuda().eval().requires_grad_(False)
    m.load_state_dict(torch.load(weights,map_location="cuda",weights_only=True))
    return m


@torch.inference_mode()
def score(data,t,arm,model):
    u=[]
    terms=[]
    for i in range(0,len(t),8):
        ids=list(range(i,min(i+8,len(t))))
        x=choose(data,t,arm,ids)
        y=data["y"][ids].cuda()
        base=x[1]
        d,shift=model(*x)
        e=y-base
        u.append((base+d).cpu())
        z=(2*e*d).mean((1,2,3,4))
        terms.extend(torch.stack((e.square().mean((1,2,3,4)),z,d.square().mean((1,2,3,4)),shift.tanh().square().mean((1,2,3,4))),1).cpu().tolist())
    return torch.cat(u),terms


def main():
    configure()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    panels=calibrated_panels()
    definition=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"CALIBRATED_DEFORMATION.md"),
                    data=sha_file(ROOT/"data.json"),calibrated=sha_file(ROOT/"calibrated_centers.json"),arms=list(ARMS),seed=42)
    if SPEC.exists():
        assert read_json(SPEC)==definition
    else:
        write(SPEC,definition)
    source=panels["sim_fit"]
    train=pd.DataFrame(source["rows"])
    order=schedule(train,42)
    raw=[]
    effects=[]
    models={}
    updates=0
    for arm in ARMS:
        folder=OUT/arm
        updates+=learn(source,train,order,arm,folder)
        models[arm]=sha_file(folder/"receipt.json")
        for step in STEPS:
            model=restore(folder,step)
            for role in ("sim_validation","new_forcing"):
                data=panels[role]
                t=pd.DataFrame(data["rows"])
                values,signed=score(data,t,arm,model)
                y=data["y"]
                rows=t.to_dict("records")
                for r in rows:
                    r["actual_dt_s"]=r["dt"]
                    r["source_equivalent_dt_s"]=r["dt"]
                    r["case"]=str(r["group"])
                view=SimpleNamespace(rows=rows,target=y,mask=torch.ones_like(y[:,0],dtype=torch.bool))
                raw.extend(dict(r,role=role) for r in records(view,values,"deformation",arm,step,42))
                effects.extend(dict(r,arm=arm,checkpoint=step,baseline=d[0],twice_dot=d[1],energy=d[2],bounded_offset_energy=d[3])
                               for r,d in zip(rows,signed))
        print(arm,"trained and scored",flush=True)
    for role in ("sim_validation","new_forcing"):
        data=panels[role]
        y=data["y"]
        table=pd.DataFrame(data["rows"])
        rows=[dict(r,actual_dt_s=r["dt"],source_equivalent_dt_s=r["dt"],case=str(r["group"])) for r in table.to_dict("records")]
        met=SimpleNamespace(rows=rows,target=y,mask=torch.ones_like(y[:,0],dtype=torch.bool))
        for step in STEPS:
            competitors={"calibrated":data["calibrated"][0],**{k:data["refs"][k] for k in ("prior_final","fixed_H","native","ordinary_logit","simple_refit","linear","empirical")}}
            for k,v in competitors.items():
                raw.extend(dict(r,role=role) for r in records(met,v,"reference",k,step,0))
    z=pd.DataFrame(raw)
    key=["role","domain","file","member","rate","origin","checkpoint","arm"]
    assert not z.duplicated([*key,"lead"]).any() and z.groupby(key).lead.nunique().eq(20).all()
    z=z.assign(first=z.mse.where(z.lead.eq(1)),early5=z.mse.where(z.lead.le(5)),late5=z.mse.where(z.lead.ge(16)))
    z.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(effects).to_csv(OUT/"utility.csv.gz",index=False,compression=GZIP)
    write(OUT/"receipt.json",dict(definition=sha_file(SPEC),fits=models,rows=len(z),updates=updates,new_native_denoises=0,
          products={p.name:sha_file(p) for p in OUT.glob("*.csv.gz")}))


if __name__=="__main__":
    main()
