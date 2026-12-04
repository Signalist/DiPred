"""Score sealed models on identical physical windows, with paired SimpleRes as reference."""
import json
import numpy as np
import pandas as pd
import torch
from research.residual_20to20.data import digest
from .common import OUT,HERE,CFG,panel,base_model,forecast,configure
from .model import Mechanism


def restore(kind,seed,last=False):
    path=OUT/(("last-" if last else "")+f"{kind}-{seed}.pt")
    ck=torch.load(path,map_location="cuda")
    m=Mechanism(kind).cuda()
    m.local.to(memory_format=torch.channels_last_3d)
    m.out.to(memory_format=torch.channels_last_3d)
    m.load_state_dict(ck["model"])
    return m.eval(),ck["step"]


def measure(y,f,d,meta,name,seed,role):
    residual=y-f
    e=residual-d
    metrics=torch.stack([residual.square(),e.square(),d.square(),2*residual*d],-1).mean((3,4))
    assert torch.allclose(metrics[...,0]-metrics[...,1],metrics[...,3]-metrics[...,2],atol=4e-9,rtol=.001)
    # Increment errors include only consecutive future leads; the first lead has a measured predecessor.
    dims=(1,2,3,4)
    mean=lambda z:z.mean(2,keepdim=True)
    dc=d-mean(d)
    rc=residual-mean(residual)
    pred=f+d
    fields={"base":residual.square().mean(dims),"mse":e.square().mean(dims),
        "Q":d.square().mean(dims),"A":(2*d*residual).mean(dims),
        "common_Q":mean(d).square().mean(dims),"common_A":(2*mean(d)*mean(residual)).mean(dims),
        "fluct_Q":dc.square().mean(dims),"fluct_A":(2*dc*rc).mean(dims),
        "base_increment":residual.diff(dim=2).square().mean(dims),"increment":e.diff(dim=2).square().mean(dims),
        "truth_power":(y-mean(y)).square().mean(dims),"forecast_power":(pred-mean(pred)).square().mean(dims)}
    for iy in range(2):
        for ix in range(2):
            sl=(Ellipsis,slice(16*iy,16*(iy+1)),slice(32*ix,32*(ix+1)))
            fields[f"region{iy}{ix}_Q"]=d[sl].square().mean(dims)
            fields[f"region{iy}{ix}_A"]=(2*d[sl]*residual[sl]).mean(dims)
    result=pd.DataFrame(torch.stack(list(fields.values()),-1).cpu().numpy(),columns=fields)
    for key in ("file","start","group","re","aoa"):
        result[key]=[r[key] for r in meta]
    return metrics.cpu().numpy(),result.assign(role=role,method=name,seed=seed)


@torch.no_grad()
def main():
    configure()
    lock=json.loads((OUT/"lock.json").read_text())
    for name,hsh in lock["weights"].items():
        assert digest(OUT/name)==hsh
    for name,hsh in lock["protocols"].items():
        assert digest(HERE/name)==hsh
    kinds=lock["formal"]
    selected=lock["family"]
    tables=[]
    leads=[]
    for role in ("fit","selection","assessment","confirmation","full_track"):
        h,b,y,meta=panel(role)
        if role=="fit":
            ix=[i for i in range(len(h)) if i%29 in (0,4,8,12,16,20,24,28)]
            h,b,y,meta=h[ix],b[ix],y[ix],[meta[i] for i in ix]
        files=np.array([r["file"] for r in meta])
        for seed in CFG["seeds"]:
            spec=base_model(seed)
            mu,sd=spec[2:]
            f=forecast(spec,h,b)
            arrays={}
            def store(name,d):
                raw,summary=measure(y,f,d,meta,name,seed,role)
                tables.append(summary)
                # All raw arrays share a single base reference.
                if "SimpleRes.mse" not in arrays:
                    arrays["SimpleRes.mse"]=raw[...,0]
                if name!="SimpleRes":
                    for j,metric in enumerate(("mse","Q","A"),1):
                        arrays[f"{name}.{metric}"]=raw[...,j]
                means=np.mean([raw[files==k].mean(0,dtype=np.float64) for k in sorted(set(files))],axis=0)
                for c,ch in enumerate(("u","v")):
                    for lead,v in enumerate(means[c],1):
                        leads.append(dict(role=role,seed=seed,method=name,channel=ch,lead=lead,
                                          base=v[0],mse=v[1],Q=v[2],A=v[3]))
            store("SimpleRes",torch.zeros_like(f))
            store("Backbone",b-f)
            for kind in kinds:
                for last in (False,True):
                    m,step=restore(kind,seed,last)
                    name=kind+("_last" if last else "")
                    parts=[m(x,p,z,mu,sd) for x,p,z in zip(h.split(12),b.split(12),f.split(12))]
                    d,t=(torch.cat(a) for a in zip(*parts))
                    store(name,d+t)
                    if kind==selected and last:
                        store(name+"_operator",t)
                        store(name+"_free",d)
                        alternate="scrambled" if kind=="time" else "old_anchor"
                        m.kind=alternate
                        alt=[m(x,p,z,mu,sd) for x,p,z in zip(h.split(12),b.split(12),f.split(12))]
                        store(name+"_replaced",torch.cat([a+v for a,v in alt]))
            np.savez_compressed(OUT/f"lead-{role}-{seed}.npz",**arrays,trajectory=files,start=np.array([r["start"] for r in meta]))
        print(role,len(meta),"done",flush=True)
    pd.concat(tables).to_csv(OUT/"window-errors.csv.gz",index=False)
    pd.DataFrame(leads).to_csv(OUT/"lead-errors.csv.gz",index=False)


if __name__=="__main__":
    main()
