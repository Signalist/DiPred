"""Measure the available benefit of rotating an issued velocity update across its components."""
import argparse
import math

import pandas as pd
import torch
import torch.nn.functional as F

from flow import CHECKPOINT
from .adaptive_temporal_pool_probe import load_reaching
from .data import ROOT
from .parent_error_state import Trajectories, mean_sq, oscillation

TAG = "vector_contrast_probe"
R = ROOT/"results"


def quarter_turn(field):
    return torch.stack((-field[:,1],field[:,0]),dim=1)


def rotate(field, side, length, residual):
    perpendicular = quarter_turn(field)

    def local_mean(x):
        moment = x.mean(dim=1).unflatten(1,(-1,length)).mean(dim=2)
        return F.avg_pool2d(moment,side)

    dot = local_mean(residual*field)
    cross = local_mean(residual*perpendicular)
    power = local_mean(field.square())
    total = dot+power
    angle = torch.atan2(cross,total).clamp(-math.pi/2,math.pi/2)
    amplitude = (total/power.clamp_min(1e-16)).clamp(.5,1.5)
    joint = ((angle.cos()*total+angle.sin()*cross)/power.clamp_min(1e-16)).clamp(.5,1.5)

    def expand(x):
        return x.repeat_interleave(length,1).repeat_interleave(side,2).repeat_interleave(side,3).unsqueeze(1)

    c,s = (expand(v) for v in (angle.cos(),angle.sin()))
    moved = c*field+s*perpendicular
    return field*expand(amplitude)-field, moved-field, moved*expand(joint)-field


@torch.inference_mode()
def collect(seed, std, role):
    bank = Trajectories(seed,role,std)
    model = load_reaching(seed,std)
    out=[]
    for j in range(1,10):
        for indices in torch.arange(len(bank.cases),device="cuda").split(8):
            features, _, _, _, applied, error = bank.batch(indices,j)
            previous, previous_applied, raw, _ = features.chunk(4,dim=1)
            history = previous+previous_applied*bank.input_units
            gates=[]
            model.observe=lambda i,d,g,m: gates.append(g)
            try:
                model(history,raw)
            finally:
                model.observe=None
            contrast = (raw[:,:,:16]-history[:,:,:16]).mean(2,keepdim=True)*.4/bank.input_units
            emitted = (gates[0]-gates[1])*contrast
            wave=oscillation(error)
            for field,signal in ((emitted,"contrast"),(applied,"applied")):
                for side in (4,8):
                    for length in (5,20):
                        adjustments=rotate(field,side,length,error)
                        fields=[mean_sq(error)]
                        for adjustment in adjustments:
                            new=error-adjustment
                            fields.extend((mean_sq(error)-mean_sq(new),mean_sq(wave)-mean_sq(oscillation(new))))
                        values = torch.stack(fields,1).tolist()
                        for index, row in zip(indices.tolist(),values):
                            file, origin, re = bank.cases[index]
                            out.append(dict(seed=seed,role=role,file=file,origin=origin,condition=re,t=20*j,
                                site=signal,tile=side,length=length,**dict(zip(("base","amplitude","amplitude_wave",
                                "rotate","rotate_wave","joint","joint_wave"),row))))
    return pd.DataFrame(out)


def summarize(rows):
    out=[]
    fields=["base","amplitude","amplitude_wave","rotate","rotate_wave","joint","joint_wave"]
    for (seed,role,site,tile,length), group in rows.groupby(["seed","role","site","tile","length"]):
        for lo,hi in ((21,40),(21,200),(161,200)):
            part=group[(group.t>=lo-1)&(group.t<hi)]
            re=part.groupby(["condition","file"])[fields].mean().groupby(level=0).mean()
            for name,v in [("equal_Re",re.mean()),*re.iterrows()]:
                scores={key+"_pp":100*v[key]/v.base for key in fields[1:]}
                out.append(dict(seed=seed,role=role,site=site,tile=tile,length=length,lo=lo,hi=hi,
                    condition=name,extra_pp=100*(v.joint-v.amplitude)/v.base,
                    extra_wave_pp=100*(v.joint_wave-v.amplitude_wave)/v.base,**scores))
    data=pd.DataFrame(out)
    data.to_csv(R/f"{TAG}_summary.csv",index=False)
    print(data.query('role=="dev" and condition=="equal_Re" and lo==21 and hi==200 and tile==4')
          .round(4).to_string(index=False),flush=True)


if __name__=="__main__":
    from reliability.backbone import configure
    configure()
    p=argparse.ArgumentParser()
    p.add_argument("--roles",nargs="+",choices=("fit","dev"),default=("dev",))
    args=p.parse_args()
    std=torch.load(CHECKPOINT,map_location="cpu")["normalization"]["std"].cuda()
    table=pd.concat([collect(seed,std,role) for seed in (42,7) for role in args.roles])
    table.to_csv(R/f"{TAG}_files.csv.gz",index=False)
    summarize(table)
