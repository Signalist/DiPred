"""Lock all choices, score full physical paths, and disrupt individual conditions."""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from . import geometry
from .panels import CACHE
from .train import CFG,DEVICE,HERE,OUT,model,setup
from research.dy_residual.data import digest,read_json,save_json
from research.dy_state.common import dataset


def spec():
    files=["model.py","train.py","protocol.json","HYPOTHESIS.md","geometry.py","panels.py","score.py"]
    receipts={}
    for proto in ("cross","same"):
        m=read_json(OUT/proto/"motion-fit.json")
        for name,v in m.items():
            p=OUT/proto/(name+".pt")
            assert digest(p)==v["sha256"]
            receipts[str(p.relative_to(OUT))]=v["sha256"]
        for seed in CFG["seeds"]:
            folder=OUT/proto/str(seed)
            r=read_json(folder/"training.json")
            assert len(r["methods"])==sum(map(len,CFG["arms"].values()))
            for name,record in r["methods"].items():
                for suff,k in (("","selected"),("-final","final")):
                    p=folder/(name+suff+".pt")
                    assert digest(p)==record[k+"_sha256"]
                    receipts[str(p.relative_to(OUT))]=digest(p)
            receipts[str((folder/"training.json").relative_to(OUT))]=digest(folder/"training.json")
    return dict(code={f:digest(HERE/f) for f in files},panels=digest(OUT/"panels.json"),weights=receipts)


def validate_lock():
    assert spec()==read_json(OUT/"freeze.json")


def swap(cases):
    n=len(cases)
    indices=[(i+n//2)%n for i in range(n)]
    assert all(cases[i]["file"]!=cases[j]["file"] for i,j in enumerate(indices))
    return indices


def metric(e,d):
    e,d=e.double(),d.double()
    mse=(e-d).square().mean((-2,-1))
    native=e.square().mean((-2,-1))
    energy=d.square().mean((-2,-1))
    direction=2*(e*d).mean((-2,-1))
    torch.testing.assert_close(native-mse,direction-energy,atol=2e-15,rtol=2e-10)
    return torch.stack((native,mse,direction,energy),-1).cpu().numpy()


class Writer:
    def __init__(self,path):
        self.handle=gzip.open(path,"wt",compresslevel=3)
        self.header=True

    def add(self,method,seed,cases,values):
        n,c,t,_=values.shape
        df=pd.DataFrame(values.reshape(-1,4),columns=["before","mse","direction","energy"])
        df.insert(0,"lead",np.tile(np.arange(t)+1,n*c))
        df.insert(0,"channel",np.tile(np.repeat(["u","v"],t),n))
        for key in ("file","group","start"):
            df.insert(0,key,np.repeat([r[key] for r in cases],c*t))
        df.insert(0,"arm",method)
        df.insert(0,"seed",seed)
        df.to_csv(self.handle,index=False,header=self.header,float_format="%.12g")
        self.header=False

    def close(self):
        self.handle.close()


@torch.no_grad()
def evaluate(proto,role):
    if role in ("cross22","foil"):
        r=read_json(OUT/(role+"-cache.json"))
        p=CACHE/(role+".pt")
        assert digest(p)==r["sha256"]
        (h,b,y),cases=torch.load(p),r["cases"]
    else:
        (h,b,y),cases=dataset(proto,role)
    writer=Writer(OUT/proto/f"{role}-raw.csv.gz")
    donors=swap(cases)
    geom_stats=[]
    for seed in CFG["seeds"]:
        nets={}
        for kind,losses in CFG["arms"].items():
            for loss in losses:
                for suffix in ("","-final"):
                    arm=f"{kind}-{loss}{suffix}"
                    net=model(kind)
                    net.load_state_dict(torch.load(OUT/proto/str(seed)/(arm+".pt"),map_location=DEVICE))
                    nets[arm]=net.eval()
        for k in range(0,len(h),4):
            take=slice(k,k+4)
            a,bb,yy=(v[take].to(DEVICE) for v in (h,b,y))
            e=yy.double()-bb.double()
            cc=cases[take]
            def write(name,delta,random_seed=seed,initial=e):
                writer.add(name,random_seed,cc,metric(initial,delta))
            if seed==CFG["seeds"][0]:
                write("Native",torch.zeros_like(bb),0)
            outputs={}
            for arm,net in nets.items():
                state=net.readout(a,bb)
                d=net.decode(state,bb)
                write(arm,d)
                outputs[arm]=d
                if arm in ("Tangent-physical","Tangent-standard"):
                    other=donors[take]
                    ah,bh=h[other].to(DEVICE),b[other].to(DEVICE)
                    variants={"shared-other-window":net.readout(ah,bh),"spatial-shuffle":state.roll(state.shape[-1]//2,-1),
                              "history-swap":net.readout(ah,bb),"base-swap":net.readout(a,bh),
                              "vertical-only":torch.cat((state[:,:1],torch.zeros_like(state[:,1:])),1)}
                    for name,changed in variants.items():
                        write(arm+"/"+name,net.decode(changed,bb))
            for ref in ("SimpleRes-physical","Wide-physical"):
                write("Tangent-physical/from-"+ref,outputs["Tangent-physical"].double()-outputs[ref].double(),
                      initial=e-outputs[ref].double())
            if seed!=CFG["seeds"][0]:
                continue
            feats,g=geometry.feature(a.double(),bb.double())
            target=geometry.tiles(e)
            coef=geometry.project(g,target)
            oracle=geometry.field(coef,bb.double())
            write("oracle-tangent",oracle,0)
            write("oracle-warp",geometry.warp(coef,bb.double()),0)
            wrong=bb.double().roll(bb.shape[-1]//2,-1)
            falsecoef=geometry.project(geometry.tangent(wrong),target)
            write("oracle-shifted",geometry.field(falsecoef,wrong),0)
            local=geometry.tiles(oracle)
            predicted=geometry.tiles(outputs["Tangent-physical"].double())
            gap=(local-predicted).square().mean((-1,-2,-3,-4))
            error_before=(target-predicted).square().mean((-1,-2,-3,-4))
            oracle_error=(target-local).square().mean((-1,-2,-3,-4))
            torch.testing.assert_close(error_before-oracle_error,gap,rtol=2e-4,atol=1e-12)
            for ix,row in enumerate(cc):
                geom_stats.append(dict(file=row["file"],start=row["start"],coef_median=coef[ix].norm(dim=-1).median().item(),
                    learned_median=nets["Tangent-physical"].readout(a,bb)[ix].norm(dim=0).median().item(),
                    oracle_mse=oracle_error[ix].item(),coefficient_gap=gap[ix].item()))
            for arm in ("Motion-physical","LeadOnly-physical","Motion-standard","LeadOnly-standard"):
                w=torch.load(OUT/proto/(arm+".pt"),map_location=DEVICE)
                d=geometry.field(feats[...,:len(w)]@w,bb.double())
                write(arm,d,0)
            if role=="selection" and k==0:
                np.savez_compressed(OUT/proto/"field.npz",trajectory=cc[0]["file"],start=cc[0]["start"],lead=10,
                    history=a[0,0,-1].cpu(),base=bb[0,0,9].cpu(),truth=yy[0,0,9].cpu(),
                    error=e[0,0,9].cpu(),oracle=oracle[0,0,9].cpu(),learned=outputs["Tangent-physical"][0,0,9].cpu())
    writer.close()
    pd.DataFrame(geom_stats).to_csv(OUT/proto/(role+"-geometry.csv"),index=False)
    print("scored",proto,role,len(cases),"windows; three fixed seeds",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["freeze","score"])
    args=p.parse_args()
    setup()
    if args.action=="freeze":
        lock=spec()
        if (OUT/"freeze.json").exists():
            validate_lock()
        else:
            save_json(OUT/"freeze.json",lock)
        print("frozen",len(lock["weights"]),"weights and training receipts",flush=True)
    else:
        validate_lock()
        for protocol in ("cross","same"):
            roles=["fit","selection","assessment"]
            if protocol=="cross":
                roles+=["cross22","foil"]
            for role in roles:
                evaluate(protocol,role)
