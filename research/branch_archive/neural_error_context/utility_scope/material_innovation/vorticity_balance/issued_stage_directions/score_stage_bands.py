"""Keep the original field bandwidth to diagnose missing signed directions."""
import argparse
from math import sqrt

import pandas as pd
import torch

from acquire_poitiers import sha_file
from capture_stage_bands import ROOT,SCOPES,load
from data_band import MatchedWindows
from episode_model import coarse
from fit_episode import strategy
from fit_horizon_state import save_receipt
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from hidden_cache import tensor_keys
from physical_scores import fit_scores
from ridge_data import FOLDS
from score_external import GZIP
from stage_geometry import advance,covariance_space,full,reverse_physical
from train_prefix import configure

DIM=512
FAMILY=("stage_updates","terminal_modes","history_modes","stage_reversed")


def pack(x):
    n=len(x)
    return x.reshape(n,2,5,4,4,8,8,8).permute(0,2,4,6,1,3,5,7).reshape(n,5,4,8,DIM)


def grid(x):
    n=len(x)
    return x.reshape(n,5,4,8,2,4,8,8).permute(0,4,1,5,2,6,3,7).reshape(n,2,20,32,64)


def low(x):
    return full(coarse(x))


def high(x):
    return x-low(x)


def space(a,f):
    return torch.stack([pack(f(x)) for x in a],dim=-1).double()


def for_band(f,base,directions,after):
    common,_=covariance_space(space(base,f))
    bases,valid={},[]
    for name,fields in directions.items():
        d=space(fields,f)
        keep=d-common@(common.mT@d)
        axes,independent=covariance_space(keep)
        bases[name]=axes
        valid.append(independent.all(dim=-1))
    mask=torch.stack(valid).all(dim=0)
    projected={}
    for name,A in bases.items():
        B=A*mask[...,None,None]*sqrt(DIM)
        co=(B.mT@pack(after).double().unsqueeze(-1)).clamp(-.15*DIM,.15*DIM)/DIM
        projected[name]=grid((B@co).squeeze(-1).float())
    return projected,mask.float().mean((1,2,3))


@torch.inference_mode()
def audit(role):
    torch.backends.cuda.matmul.allow_tf32=False
    archive,identity=load()
    bank=MatchedWindows()
    output=ROOT/"bands"/role
    output.mkdir(exist_ok=True,parents=True)
    trace,raw=[],[]
    for f,_ in enumerate(FOLDS):
        _,_,panels,_,_,cutoff,*_=bank.fold(f)
        head,_=strategy(role,f,42,cutoff)
        for p in panels:
            if p.scope not in SCOPES:
                continue
            z=p.data["x"]
            predicted=p.data["refs"]
            from regime_data import HISTORY
            b,h=(predicted[n] for n in ("native",HISTORY))
            a=head(p,slice(None))
            true=p.data["y"]-a
            s=torch.stack([archive[i] for i in tensor_keys(z)]).to(z)
            torch.testing.assert_close(s[:,3],b,atol=2e-4,rtol=.001)
            diff=torch.cat((s[:,:3],b[:,None]),dim=1).diff(dim=1).unbind(1)
            b1,b2=advance(b,z)
            h1,h2=advance(h,z)
            direction=dict(stage_updates=diff,terminal_modes=(b-h,b1,b2),history_modes=(h-z.mean(dim=2,keepdim=True),h1,h2),
                           stage_reversed=tuple(reverse_physical(d) for d in diff))
            new=(a-h,h-z[:,:,-1:])
            base=true.square().mean((1,2,3,4))
            two,parts={},{ }
            records(raw,p,f,"fine_anchor",0,42,a.cpu())
            for name,transform in (("low",low),("high",high)):
                actual=transform(true)
                candidate,mask=for_band(transform,new,direction,actual)
                within=actual.square().mean((1,2,3,4))
                parts[name]=within
                for k,c in candidate.items():
                    value=(actual-c).square().mean((1,2,3,4))
                    entire=(true-c).square().mean((1,2,3,4))
                    assert (entire<=base+1e-8).all()
                    effect=within-value
                    torch.testing.assert_close(base-entire,effect,atol=3e-8,rtol=1e-4)
                    label=f"fine_{name}_{k}"
                    records(raw,p,f,label,0,42,(a+c).cpu())
                    for m,stats in zip(p.data["rows"][["file","rate","group","boundary"]].to_dict("records"),
                                       torch.stack((base,within,value,entire,mask),dim=1).cpu().tolist()):
                        trace.append(dict(**m,scope=p.scope,fold=f,kind=k,band=name,base=stats[0],band_base=stats[1],
                                          band_new=stats[2],mse=stats[3],rank_mask=stats[4]))
                    two[name,k]=c
            torch.testing.assert_close(parts["low"]+parts["high"],base,atol=2e-8,rtol=1e-5)
            for k in FAMILY:
                name=f"fine_joint_{k}"
                records(raw,p,f,name,0,42,(a+two["low",k]+two["high",k]).cpu())
        print("native grid directional oracle in disjoint spectral bands",role,f,flush=True)
    data=with_columns(pd.DataFrame(raw))
    key=["scope","file","rate","boundary","arm","seed"]
    assert not data.duplicated(key+["lead"]).any() and data.groupby(key).lead.nunique().eq(20).all()
    data.to_csv(output/"physical_leads.csv.gz",index=False,compression=GZIP)
    t=pd.DataFrame(trace)
    t.to_csv(output/"full_window.csv",index=False)
    q=["scope","rate","kind","band"]
    numeric=["base","band_base","band_new","mse","rank_mask"]
    c=t.groupby([*q,"file"])[numeric].mean().groupby(level=q).mean()
    c.assign(base_share_pct=100*c.band_base/c.base,band_gain_pct=100*(1-c.band_new/c.band_base),
             full_gain_pct=100*(1-c.mse/c.base)).to_csv(output/"summary.csv")
    names=sorted(set(data.arm)-{"fine_anchor"})
    pairs=[(x,"fine_anchor") for x in names]
    pairs.extend((f"fine_{band}_stage_updates",f"fine_{band}_{other}")
                 for band in ("low","high","joint") for other in FAMILY if other!="stage_updates")
    fit_scores(data,pairs,[0]).to_csv(output/"paired.csv",index=False)
    save_receipt(output,"receipt.json",code=sha_file(__file__),capture=identity,data=bank.provenance,
                 target_fit="diagnostic oracle only",new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--role",choices=("mixed","measured"),default="mixed")
    args=cli.parse_args()
    configure()
    audit(args.role)
