"""Separate decoder constraints, fitting, and target-informed temporal transport."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from block_data import AXES, HERE, assemble, blocks, direction, mixture, project
from fit_block_state import OUT as FIT
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from kinematics_data import digest
from state_head import BlockHead, forecast, pack

OUT = HERE/"decoder_audit"
LAGS = (1,4)


def upsample_projector(coarse,fine,device):
    eye = torch.eye(coarse,device=device,dtype=torch.float64)[:,None,None]
    matrix = F.interpolate(eye,size=(1,fine),mode="bilinear",align_corners=False)[:,0,0].T
    q,_ = torch.linalg.qr(matrix,mode="reduced")
    return q@q.T


def spatial_fit(target,unit):
    """Exact projection into the image of the bilinear decoder followed by the block projector."""
    height,width = target.shape[-2:]
    ph = upsample_projector(height//2,height,target.device)
    pw = upsample_projector(width//2,width,target.device)
    z = ph@target@pw
    p = ph@unit@pw
    g = p.square().mean(AXES,keepdim=True)
    k = (blocks(z)*p).mean(AXES,keepdim=True)
    coefficient = torch.where(g<1-1e-10,k/(1-g).clamp_min(1e-10),0.)
    output = project(z+(p*coefficient).reshape_as(z),unit)
    normal_residual = ph@project(target-output,unit)@pw
    assert normal_residual.abs().max()<1e-6
    torch.testing.assert_close((output*(target-output)).mean((1,2,3,4)),
                               torch.zeros_like(output[:,0,0,0,0]),atol=2e-10,rtol=0)
    return output


def squared(x):
    return x.square().mean((1,2,3,4))


@torch.inference_mode()
def terms(meta,bank,points,alpha):
    h,n = (v.cuda() for v in points)
    e = bank["y"].cuda()-mixture(h,n,alpha)
    raw,comparison = e.double(),(n-h).double()
    u = direction(comparison)
    target = project(raw,u)
    reconstruction = spatial_fit(target,u)
    direct = dict(mse=squared(raw),highpass=squared(target),decoder_energy=squared(reconstruction))
    for lag in LAGS:
        translated = torch.cat((torch.zeros_like(target[:,:,:lag]),target[:,:,:-lag]),2)
        permitted = project(translated,u)
        direct[f"lag{lag}_dot"] = (permitted*target).mean((1,2,3,4))
        direct[f"lag{lag}_energy"] = squared(permitted)
    return meta.assign(**{k:v.cpu().numpy() for k,v in direct.items()})


@torch.inference_mode()
def learned(features,bank,folder,checkpoints=(240,480)):
    cols = ["arm","checkpoint","point","anchor"]
    values = []
    for arm in ("signed_recurrent","signed_parallel","motion_recurrent"):
        for step in checkpoints:
            root = folder/arm
            trusted(root,f"step{step}.pt")
            net = BlockHead(features.phase.shared.shape[1]).cuda().eval()
            net.load_state_dict(torch.load(root/f"step{step}.pt",map_location="cpu",weights_only=True))
            y = bank["y"].cuda()
            values.append(dict(zip(cols,(arm,step,squared(y-forecast(net,features,arm)).cpu().numpy(),
                                         squared(y-features.anchor).cpu().numpy()))))
    return values


def source_coef(train,lag):
    names = [f"lag{lag}_dot",f"lag{lag}_energy"]
    mean = train.groupby(["domain","file"])[names].mean().groupby(level=0).mean().mean()
    return float(np.clip(mean.iloc[0]/max(mean.iloc[1],1e-20),-1,1))


def run():
    OUT.mkdir(exist_ok=True)
    train,held,alpha,_,identity = assemble()
    all_cases,action_rows = [],[]
    cols = ["domain","panel","file","phase","member","origin","rate","input_sha256"]
    arch = FIT/"42"
    for rows,book,points in (train,*held):
        log = []
        for a in np.array_split(np.arange(len(rows)),max(1,(len(rows)+31)//32)):
            log.append(terms(rows.iloc[a],{k:v[a] for k,v in book.items()},[r[a] for r in points],alpha))
        all_cases.append(pd.concat(log,ignore_index=True))
        for q in learned(pack(rows,book,points,alpha),book,arch):
            action_rows.append(rows[cols].assign(**q))
    cat = pd.concat(all_cases,ignore_index=True)
    assert (cat.decoder_energy<=cat.highpass+1e-9).all()
    fit = cat[cat.phase.eq("fit")]
    for lag in LAGS:
        coefficient = source_coef(fit,lag)
        v = np.full(len(cat),coefficient)
        for fold,subset in fit.groupby("field_fold"):
            v[subset.index] = source_coef(fit[fit.field_fold.ne(fold)],lag)
        cat[f"lag{lag}_coefficient"] = v
        cat[f"true_lag{lag}_gain"] = 2*v*cat[f"lag{lag}_dot"]-v*v*cat[f"lag{lag}_energy"]
    keys = ["phase","domain","panel"]
    numerical = ["mse","highpass","decoder_energy",*[f"true_lag{j}_gain" for j in LAGS]]
    grouped = cat.groupby([*keys,"file"])[numerical].mean().groupby(level=keys).mean()
    grouped["decoder_share"] = grouped.decoder_energy/grouped.highpass
    grouped["decoder_ceiling_pct"] = 100*grouped.decoder_energy/grouped.mse
    for lag in LAGS:
        grouped[f"true_lag{lag}_pct"] = 100*grouped[f"true_lag{lag}_gain"]/grouped.mse
    cat.to_csv(OUT/"offline_windows.csv.gz",index=False,compression=GZIP)
    grouped.reset_index().to_csv(OUT/"summary.csv",index=False)
    a = pd.concat(action_rows,ignore_index=True)
    a.to_csv(OUT/"learned_windows.csv.gz",index=False,compression=GZIP)
    dims = [*keys,"arm","checkpoint"]
    files = a.groupby([*dims,"file"])[["point","anchor"]].mean().groupby(level=dims).mean()
    files = files.assign(gain_pct=100*(1-files.point/files.anchor))
    files.reset_index().to_csv(OUT/"learned_summary.csv",index=False)
    save(OUT,code=digest(Path(__file__)),data=identity,fit=digest(arch/"receipt.json"),offline_truth_only=True,
         new_native_denoises=0,new_confirmation_opened=0)
    print(grouped[["decoder_share","decoder_ceiling_pct","true_lag1_pct","true_lag4_pct"]].round(4).to_string())


if __name__=="__main__":
    setup()
    run()
