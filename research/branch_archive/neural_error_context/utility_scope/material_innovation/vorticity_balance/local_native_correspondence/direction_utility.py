"""Measure which legal local geometry predicts signed use of the issued Native direction."""
import argparse
from pathlib import Path

import pandas as pd
import torch
from torch.nn import functional as F

from acquire_poitiers import sha_file
from data_band import MatchedWindows
from episode_model import UNIT,coarse
from fit_episode import strategy
from fit_hidden import signed_rows
from fit_horizon_state import save_receipt
from fit_match import pack
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_patch import clocks
from hidden_cache import HiddenArchive,RECORD,tensor_keys
from local_match import local_bank,sites
from medium_matching import matched_ids
from regime_data import HISTORY
from ridge_data import FOLDS
from score_external import GZIP
from train_prefix import configure

ROOT=Path(__file__).resolve().parent
ARMS=("fitted_constant","fitted_motion","fitted_geometry","fitted_wrong_sites","fitted_history_geometry")
TILE=(4,8,8)
ABS=1e-12


def tile(a):
    return F.avg_pool3d(a,TILE)


def expand(a):
    return a.repeat_interleave(4,dim=2).repeat_interleave(8,dim=3).repeat_interleave(8,dim=4)


def contrast(q,s,e,wrong=False):
    # The ten velocity channels exclude the two time tags and have equal unit normalization.
    k=F.normalize(local_bank(s[:,:10]),dim=-1).flatten(3,4)
    v=local_bank(e).flatten(3,4)
    if wrong:
        k=k.unflatten(3,(6,9)).flip(4).flatten(3,4)
    normalized=F.normalize(sites(q[:,:10]),dim=-1)
    score=torch.einsum("nhwtd,nhwkd->nhwtk",normalized,k)
    weights=(score*5).softmax(dim=-1)
    retrieved=torch.einsum("nhwtk,nhwkd->ndthw",weights,v)
    center=score.unflatten(-1,(6,9))[...,4].amax(dim=-1)
    strongest=score.amax(dim=-1)
    avg=score.mean(dim=-1)
    spread=score.std(dim=-1)
    return torch.cat((torch.stack((center,strongest,avg,spread),dim=1).permute(0,1,4,2,3),retrieved),dim=1)


def inputs(p,slots,archive,anchor,proxy):
    packet=pack(p,slots,archive,anchor,proxy)
    u=packet.episode
    x,r=clocks(p,slots)
    f=p.data["refs"]
    template=f["native"][slots]-f[HISTORY][slots]
    e=p.data["y"][slots]-u.anchor
    local_activity=coarse(x.diff(dim=2).square().mean((1,2),keepdim=True)).sqrt().expand_as(u.current[:,:1])
    past_speed=coarse(x.square().mean((1,2),keepdim=True)).sqrt().expand_as(local_activity)
    spread=coarse(template.square().mean(dim=1,keepdim=True)).sqrt()
    accel=coarse(u.anchor.diff(dim=2,prepend=x[:,:,-1:]).square().mean(dim=1,keepdim=True)).sqrt()
    low=torch.cat((past_speed/UNIT,local_activity/UNIT,spread/UNIT,accel/UNIT,u.current[:,10:12]),dim=1)
    local=F.avg_pool3d(low,(4,2,2))
    features={"fitted_constant":local[:,:0],"fitted_motion":local}
    correspondence={"fitted_geometry":(packet.native_query,False),"fitted_wrong_sites":(packet.native_query,True),
                    "fitted_history_geometry":(packet.historical_query,False)}
    for k,(q,wrong) in correspondence.items():
        z=contrast(q,u.history_features,u.outcomes,wrong)
        features[k]=torch.cat((local,F.avg_pool3d(z,(4,2,2))),dim=1)
    stats=[tile(v.mean(dim=1,keepdim=True)) for v in (template.square(),template*e,e.square())]
    return u.anchor,template,features,*stats,r


def vec(x):
    return x.flatten(2).transpose(1,2).double()


def solve(parts,meta):
    reference={}
    counts=meta.file.map(meta.file.value_counts()).to_numpy()
    energy=torch.cat([x[3] for x in parts])
    aligned=torch.cat([x[4] for x in parts])
    clock=torch.cat([x[-1] for x in parts])
    for name in ARMS:
        src=torch.cat([x[2][name] for x in parts])
        axes=vec(src) if src.shape[1] else energy.flatten(2).transpose(1,2)[:,:,:0].double()
        rows=[]
        for rate in (1,2):
            keep=clock==rate
            z=axes[keep]
            w=energy.new_tensor(1/counts)[keep].double()
            w=w/w.sum()
            if z.shape[-1]:
                c=(z.mean(1)*w[:,None]).sum(0)
                s=((z-c).square().mean(1)*w[:,None]).sum(0).sqrt().clamp_min(.01)
                z=(z-c)/s
            else:
                c=s=z.new_empty(0)
            x=torch.cat((z,z.new_ones((*z.shape[:-1],1))),dim=-1)
            e=vec(energy[keep])*w[:,None,None]
            a=vec(aligned[keep])*w[:,None,None]
            weight=x.transpose(1,2)
            gram=(weight@(x*e)).sum(0)
            rhs=(weight@a).sum(0)
            penalty=.03*e.sum().clamp_min(ABS)
            damp=torch.eye(len(gram),device=x.device,dtype=x.dtype)*penalty
            damp[-1,-1]=1e-10
            beta=torch.linalg.solve(gram+damp,rhs).flatten()
            rows.append((c,s,beta))
        reference[name]=rows
    return reference


def coefficients(fit,feature,clock,energy):
    out=torch.empty_like(energy)
    for i,(center,scale,w) in enumerate(fit,1):
        keep=clock==i
        if len(center):
            pred=(vec(feature[keep])-center)/scale@w[:-1]+w[-1]
            value=pred.view(*out[keep].shape).clamp(-1,1).to(out)
            out[keep]=value
        else:
            out[keep]=w[-1].clamp(-1,1).to(out)
    return out


@torch.inference_mode()
def run(role):
    torch.backends.cuda.matmul.allow_tf32=False
    bank,archive=MatchedWindows(),HiddenArchive()
    out=ROOT/"direction"/role
    out.mkdir(exist_ok=True,parents=True)
    matrices,points,utility=[],[],[]
    for fold,_ in enumerate(FOLDS):
        a,b,panels,matches,_,cutoff,*_=bank.fold(fold)
        n=len(a.data["rows"])
        take=matched_ids(matches,n)
        pairs=[(a,take["measured"]),(b,[j-n for j in take["numerical"]])]
        pairs=pairs if role=="mixed" else pairs[:1]
        anchor,aux=strategy(role,fold,42,cutoff)
        train=[inputs(p,ix,archive,anchor,aux) for p,ix in pairs]
        meta=pd.concat([p.data["rows"].iloc[ix].assign(file=str(j)+":"+p.data["rows"].iloc[ix].file)
                        for j,(p,ix) in enumerate(pairs)],ignore_index=True)
        scores=solve(train,meta)
        seen={t for p,ix in pairs for t in tensor_keys(p.data["x"][ix])}
        for p in panels:
            assert seen.isdisjoint(tensor_keys(p.data["x"]))
            center,d,features,energy,align,loss,clock=inputs(p,slice(None),archive,anchor,aux)
            values={"oracle_true_direction":(align/energy.clamp_min(ABS)).clamp(-1,1)}
            values.update({k:coefficients(scores[k],features[k],clock,energy) for k in ARMS})
            records(points,p,fold,"direction_anchor",0,42,center.cpu())
            for k,coef in values.items():
                point=center+d*expand(coef)
                actual=tile((point-p.data["y"]).square().mean(dim=1,keepdim=True))
                exact=loss-2*coef*align+coef.square()*energy
                torch.testing.assert_close(actual,exact,atol=4e-8,rtol=1e-5)
                records(points,p,fold,k,0,42,point.cpu())
                signed_rows(utility,p,k,role,fold,42,0,point.cpu(),(point-center).cpu())
                scalar=torch.stack((loss,energy,align,coef,actual),dim=-1).flatten(1,4).cpu().tolist()
                keys=p.data["rows"][["file","group","boundary","rate"]].to_dict("records")
                for info,parts in zip(keys,scalar):
                    for j,(base,e,a,scale,mse) in enumerate(parts):
                        matrices.append(dict(**info,scope=p.scope,fold=fold,arm=k,tile=j,base=base,
                                             proposal_energy=e,alignment=a,coefficient=scale,mse=mse))
        print("same file paired signed utility direction",role,fold,flush=True)
    pd.DataFrame(matrices).to_csv(out/"tile_values.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(utility).to_csv(out/"signed_utility.csv.gz",index=False,compression=GZIP)
    data=with_columns(pd.DataFrame(points))
    data.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    vals=pd.DataFrame(matrices)
    cols=["base","proposal_energy","alignment","mse"]
    keys=["scope","rate","arm"]
    panel=vals.groupby(keys+["file"])[cols].mean().groupby(level=keys).mean()
    panel.assign(gain_pct=100*(1-panel.mse/panel.base)).to_csv(out/"summary.csv")
    save_receipt(out,"receipt.json",code=sha_file(__file__),adapter=sha_file(ROOT/"local_match.py"),
                 source=bank.provenance,native=sha_file(RECORD/"receipt.json"),new_native_denoises=0,
                 new_confirmation_opened=0)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--role",choices=("mixed","measured"),default="mixed")
    args=cli.parse_args()
    configure()
    run(args.role)
