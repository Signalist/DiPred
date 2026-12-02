"""Track a signed parent offset through actual corrected feedback in paired source forks."""
import argparse

import pandas as pd
import torch

from .data import Episodes, ROOT, groups
from .decoder_error_state import perpendicular
from .even_moment_student import asset as state_asset, blocks, inputs, linear, pixels, wave
from .even_response_probe import Counterfactual, issued
from .inflow_observability import Observer
from wake_audit.evaluate import configure


class Captured(Counterfactual):
    def draw(self,h,seeds=None,capture=False):
        self.field,extra=super().draw(h,seeds,capture)
        return self.field,extra


def expanded(z):
    # Reconstruct the very same four five-frame block averages as the student.
    return z.reshape(len(z),2,4,32,64).repeat_interleave(5,2)


def shape(d,p):
    return perpendicular(wave(d),wave(p))


def outcomes(p,e,d):
    axes=(1,2,3,4)
    directional=shape(d,p)
    return torch.stack(((e*d).mean(axes),d.square().mean(axes),
                        (directional*e).mean(axes),directional.square().mean(axes),
                        (wave(d)*wave(e)).mean(axes),wave(d).square().mean(axes),
                        e.square().mean(axes)),1)


@torch.inference_mode()
def experiment(seed):
    ds=Episodes("dipred","fit")
    m=Observer()
    m.gain.path.native=Captured(m.gain.path.native.native)
    ck=torch.load(state_asset(seed),map_location="cuda")
    rule=ck["observer"]["coef"]
    held=set(ck["calibration_files"])
    cases=ds.cases(200,"fit",seed)
    rows=[r for f in sorted({r["file"] for r in cases}) for r in [v for v in cases if v["file"]==f][::2]]
    out=[]
    obs=[]
    labels=["align","energy","shape_align","shape_energy","wave_align","wave_energy","base"]
    for batch in groups(rows,4):
        s=ds.load(batch,200)
        x=s[:,:,:20].contiguous()
        m.gain.begin(x,200,"ordered",[r["group"] for r in batch])
        for t in range(0,200,20):
            h=m.gain.path.strong.h
            p=issued(m,h,t,batch)
            if t not in (20,80,140):
                continue
            feat=inputs(x,h,m.gain.path.native.field,p,t)
            est=expanded(linear(pixels(feat),rule).transpose(1,2))
            pairs=[]
            for j in range(2):
                draws=[issued(m,h,t,batch,450317+seed+j*133,k) for k in (1,-1)]
                pairs.append((draws[0]+draws[1])*.5-p)
            oracle=(pairs[0]+pairs[1])*.5
            projected=expanded(blocks(oracle))
            child=issued(m,p,t+20,batch)
            values={"oracle":oracle,"oracle_blocks":projected,"oracle_mean":oracle.mean(2,keepdim=True).expand_as(p),
                    "oracle_shape":shape(oracle,p),"estimate":est,"estimate_shape":shape(est,p),
                    "estimate_mean":est.mean(2,keepdim=True).expand_as(p),
                    "estimate_reversed":shape(est.flip(2),p)}
            axes=(1,2,3,4)
            for mode,a,b in (("full",est,projected),("shape",shape(est,p),shape(projected,p)),
                             ("mean",est.mean(2),projected.mean(2))):
                dims=tuple(range(1,a.ndim))
                stats=torch.stack(((a-b).square().mean(dims),b.square().mean(dims),
                                   (a*b).mean(dims),a.square().mean(dims)),1).cpu().tolist()
                for r,v in zip(batch,stats):
                    obs.append(dict(file=r["file"],condition=r["re"],origin=r["start"],t=t,
                                    held=r["file"] in held,mode=mode,regression_mse=v[0],power=v[1],align=v[2],energy=v[3]))
            for mode,d in values.items():
                c=issued(m,(p+d).contiguous(),t+20,batch)
                for stage,ref,y,change in (("parent",p,s[:,:,20+t:40+t],d),("child",child,s[:,:,40+t:60+t],c-child)):
                    stats=outcomes(ref,y-ref,change).cpu().tolist()
                    for r,v in zip(batch,stats):
                        out.append(dict(file=r["file"],condition=r["re"],origin=r["start"],t=t,
                                        held=r["file"] in held,mode=mode,stage=stage,**dict(zip(labels,v))))
            m.gain.path.strong.h=p
    f=pd.DataFrame(out)
    o=pd.DataFrame(obs)
    f.to_csv(ROOT/"results"/f"parent_offset_transfer_s{seed}.csv.gz",index=False)
    o.to_csv(ROOT/"results"/f"parent_offset_observation_s{seed}.csv.gz",index=False)
    o=o[o.held].groupby(["mode","condition","file"])[["regression_mse","power"]].mean().groupby(["mode","condition"]).mean().groupby("mode").mean()
    print("offset fit",seed,(1-o.regression_mse/o.power).to_dict(),flush=True)
    f=f[f.held].groupby(["mode","stage","condition","file"])[labels].mean().groupby(["mode","stage","condition"]).mean().groupby(["mode","stage"]).mean()
    f["mse_gain_pct"]=100*(2*f["align"]-f["energy"])/f["base"]
    f["direction_pct"]=100*(2*f.shape_align-f.shape_energy)/f["base"]
    print(f[["mse_gain_pct","direction_pct"]].unstack().to_string(),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--seed",type=int,default=42)
    args=ap.parse_args()
    configure("cuda")
    experiment(args.seed)
