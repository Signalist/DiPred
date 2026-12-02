"""Evaluate observed and estimated changes of remaining error over 5, 20, 40 and 80 frames."""
import argparse

import numpy as np
import pandas as pd
import torch

from .data import ROOT
from .residual_change import ARMS, ChangeHead, dataset, files, state_for
from .residual_change_data import TAG


def energy(x):
    return x.square().flatten(1).mean(1)


def metrics(truth, prediction, base):
    a=energy(truth)
    b=energy(prediction)
    d=energy(truth-prediction)
    return torch.stack((a,b,(a+b-d)*.5,a-d,base),1).cpu().tolist()


def differences(x, group, lag):
    # x is [episode,window,velocity,segment,y,x]. Exclude the first target window.
    if group=="segment":
        all_steps=x.transpose(2,3).flatten(1,2)
        return all_steps[:,4:]-all_steps[:,4-lag:-lag]
    window=x.mean(3)
    return window[:,lag:]-window[:,:-lag]


@torch.inference_mode()
def analyze(data, seed, arms, width, role):
    entries=[]
    cases=data["config"]["episodes"]
    for arm in arms:
        model=ChangeHead(width,arm).to(device="cuda",memory_format=torch.channels_last_3d)
        ck=torch.load(files(seed,arm,width)[0],map_location="cpu")
        model.load_state_dict(ck["model"])
        for i in range(0,len(cases),8):
            x,e,base=(data[k][i:i+8] for k in ("x","e","mse"))
            v=[];pred=past=None
            for j in range(10):
                pred=model(x[:,j],state_for(model,pred,past))
                v.append(pred);past=e[:,j]
            v=torch.stack(v,1)
            for level,lag in (("segment",1),("window",1),("window",2),("window",4)):
                target=differences(e,level,lag)
                estimate=differences(v,level,lag)
                period=5 if level=="segment" else 20*lag
                ref=base[:,1 if level=="segment" else lag:].mean(1)
                for case,row in zip(cases[i:i+8],metrics(target,estimate,ref)):
                    entries.append(dict(file=case[0],origin=case[1],condition=case[2],arm=arm,width=width,
                                        seed=seed,role=role,component=f"change_{period}",**dict(zip(
                                            ("energy","pred_energy","dot","gain","base"),row))))
            v=v[:,1:];e=e[:,1:];base=base[:,1:].mean(1)
            # Constant + changing window mean + within-window bin variations.
            em=e.mean(3,keepdim=True);vm=v.mean(3,keepdim=True)
            ec=em.mean(1,keepdim=True);vc=vm.mean(1,keepdim=True)
            for name,t,z in (("constant",ec,vc),("window_evolution",em-ec,vm-vc),
                             ("within",e-em,v-vm),("all_segments",e,v)):
                for case,row in zip(cases[i:i+8],metrics(t,z,base)):
                    entries.append(dict(file=case[0],origin=case[1],condition=case[2],arm=arm,width=width,
                        seed=seed,role=role,component=name,**dict(zip(("energy","pred_energy","dot","gain","base"),row))))
    return pd.DataFrame(entries)


def summarize(out):
    keys=["role","width","seed","arm","component"]
    m=["energy","pred_energy","dot","gain","base"]
    files=out.groupby(keys+["condition","file"])[m].mean()
    strata=files.groupby(keys+["condition"]).mean()
    equal=strata.groupby(keys).mean().assign(condition="equal_Re").set_index("condition",append=True)
    tab=pd.concat((strata,equal)).reset_index()
    tab["r2_pct"]=100*tab.gain/tab.energy
    tab["cos"]=tab["dot"]/(tab.energy*tab.pred_energy).pow(.5)
    tab["gain_pp_total"]=100*tab.gain/tab.base
    return tab


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--width",type=int,default=12)
    p.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    p.add_argument("--seeds",type=int,nargs="+",default=[42,7])
    a=p.parse_args()
    from reliability.backbone import configure
    configure()
    pieces=[analyze(dataset(seed,role),seed,a.arms,a.width,role) for seed in a.seeds for role in ("dev","fit")]
    all_rows=pd.concat(pieces,ignore_index=True)
    all_rows.to_csv(ROOT/"results"/f"{TAG}_scales_w{a.width}_records.csv.gz",index=False)
    result=summarize(all_rows)
    result.to_csv(ROOT/"results"/f"{TAG}_scales_w{a.width}_summary.csv",index=False)
    print(result.query('condition=="equal_Re" and role=="dev" and component=="change_20"')[["arm","seed","cos","r2_pct"]].to_string(index=False))
