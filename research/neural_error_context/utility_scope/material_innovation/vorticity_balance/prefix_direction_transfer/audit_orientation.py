"""Locate axial and perpendicular opportunity and test a matched small readout."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from acquire_poitiers import sha_file, write
from data_band import MatchedWindows
from episode_data import Support
from fit_complement import load, predict
from fit_complement_native import lawful
from fit_direction_readout import FINE, MEDIA, ROOT, assemble, sources
from fit_hidden import signed_rows
from fit_horizon_state import save_receipt
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from hidden_cache import HiddenArchive, RECORD
from medium_matching import matched_ids
from observed_response import rotate
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

KERNEL = (4,8,8)
ARM = ("observed_raw", "observed_signed", "observed_mismatched", "observed_unsigned")
RIDGE = .15


def block(x):
    return F.avg_pool3d(x, KERNEL)


def repeat(x):
    for axis, n in enumerate(KERNEL,2):
        x = x.repeat_interleave(n,dim=axis)
    return x


def design(case, arm):
    base = F.avg_pool3d(case.query,(4,2,2))
    kind = arm.replace("observed_","response_")
    support = case.support[kind]
    basic = F.avg_pool3d(support[:,:6].mean(dim=2,keepdim=True),(1,2,2))
    auxiliary = F.avg_pool3d(support[:,6:].mean(dim=2,keepdim=True),(1,2,2))
    live = torch.cat((base,basic.expand(-1,-1,5,-1,-1),auxiliary.expand(-1,-1,5,-1,-1)),dim=1)
    power = (block(case.direction.square().mean(dim=1,keepdim=True)) + 1e-10).sqrt() / .1
    return torch.cat((live,power),dim=1).movedim(1,-1).double()


def phase_stats(case, truth, dynamic):
    e,d = (truth-case.anchor).double(),case.direction.double()
    if dynamic:
        e,d = e-e.mean(dim=2,keepdim=True),d-d.mean(dim=2,keepdim=True)
    b = block(d.square().mean(dim=1,keepdim=True))
    p = block((e*d).mean(dim=1,keepdim=True))
    q = block((e*rotate(d)).mean(dim=1,keepdim=True))
    risk = block(e.square().mean(dim=1,keepdim=True))
    for k,v in (('axis',p),('perpendicular',q)):
        assert (v.square()<=b*risk+1e-13).all(),k
    return torch.cat((risk,b,p,q),dim=1)


def oracle(stats):
    r,h,a,b = stats.unbind(1)
    denom = h.clamp_min(1e-12)
    straight = a.square()/denom
    turn = (a.square()+b.square())/denom
    assert (turn<=r+1e-12).all()
    preserve = 2*(a.square()+b.square()).sqrt()-h
    raw = 2*a-h
    return torch.stack((r,h,raw,straight,turn,preserve),dim=1)


def train(case, actual, file, arm, rotating):
    p = design(case,arm).flatten(1,3)
    cols = p.shape[-1]
    b = phase_stats(case,actual,False)
    counts = pd.Series(file).map(pd.Series(file).value_counts()).to_numpy()
    file_weight = torch.as_tensor(1/counts,device=p.device)
    obs_weight = b[:,1].flatten(1) * file_weight[:,None]
    weighted = obs_weight[...,None]
    size = weighted.sum()
    mean = (p*weighted).sum(dim=(0,1))/size
    std = (((p-mean).square()*weighted).sum(dim=(0,1))/size).sqrt().clamp_min(.008)
    z = (p-mean)/std
    z = torch.cat((torch.ones_like(z[:,:,:1]),z),dim=-1)
    src = b[:,2:(4 if rotating else 3)].movedim(1,-1).flatten(1,3)*file_weight[:,None,None]
    row = z.reshape(-1,cols+1)
    system = row.T @ (row*weighted.reshape(-1,1))
    reg = RIDGE*size*torch.eye(cols+1,device=z.device,dtype=z.dtype)
    reg[0,0] = 0
    rhs = row.T @ src.reshape(row.shape[0],-1)
    weights = torch.linalg.solve(system+reg,rhs)
    return mean,std,weights


def decode(case, arm, fitted):
    u, s, b = fitted
    feat = (design(case,arm)-u)/s
    pos = torch.cat((torch.ones_like(feat[...,:1]),feat),dim=-1)
    coef = (pos @ b).movedim(-1,1)
    a = repeat(coef[:, :1])*case.direction
    if coef.shape[1]>1:
        a = a+repeat(coef[:,1:])*rotate(case.direction)
    return a.to(case.direction)


def run(role, seed):
    torch.backends.cuda.matmul.allow_tf32=False
    data, hidden, helper = MatchedWindows(), HiddenArchive(), Support()
    out = ROOT/f"orientation/{role}_{seed}"
    out.mkdir(exist_ok=True,parents=True)
    sums, rows, utility, learned = [],[],[],{}
    for f,_ in enumerate(FOLDS):
        a,b,panels,matching,_,cutoff,*_ = data.fold(f)
        matched = matched_ids(matching,len(a.data["rows"]))
        medium = "numerical" if role=="measured" else "measured"
        partner = b if medium=="numerical" else a
        start = len(a.data["rows"]) if medium=="numerical" else 0
        ids = [i-start for i in matched[medium]]
        head, scaling, prefix, identity = sources(seed,f,role)
        folder = FINE/f"{f}/complement_native"
        assert sha_file(folder/"receipt.json")==read_json(FINE/"receipt.json")["fits"][f"{f}/complement_native"]
        net = load(folder,960,cutoff)

        def build(p, ix=None):
            anchor = p.base()+predict(net,lawful(p,cutoff,helper,"complement_native"),"high_history").to(p.direct)
            return assemble(p,head,scaling,prefix,hidden,anchor,ix)

        fit = build(partner,ids)
        fits = {}
        for mode,arm,angular in [(v,v,True) for v in ARM]+[("observed_axis","observed_signed",False)]:
            prepared = train(fit,partner.data["y"][ids],partner.data["rows"].iloc[ids].file.to_numpy(),arm,angular)
            fits[mode] = arm,prepared
            learned[f"{f}/{mode}"] = [x.cpu().tolist() for x in prepared]
        for p in panels:
            case = build(p)
            targets = p.data["y"]
            metadata = p.data["rows"][["file","group","rate","boundary"]].to_dict("records")
            for variant in ("full","dynamic"):
                moments = oracle(phase_stats(case,targets,variant=="dynamic")).mean(dim=(-1,-2)).cpu().tolist()
                for row, block_values in zip(metadata,moments):
                    for j,values in enumerate(zip(*block_values)):
                        sums.append(dict(scope=p.scope,fold=f,variant=variant,block=j+1,**row,reference_mse=values[0],
                                         direction_energy=values[1],unscaled_gain=values[2],axis_oracle_gain=values[3],
                                         angular_oracle_gain=values[4],equal_energy_oracle_gain=values[5]))
            records(rows,p,f,"orientation_anchor",0,seed,case.anchor.cpu())
            for mode,(arm,readout) in fits.items():
                delta = decode(case,arm,readout).cpu()
                point = case.anchor.cpu()+delta
                assert torch.equal(point[:,:,0],case.anchor[:,:,0].cpu()) and torch.isfinite(point).all()
                records(rows,p,f,mode,0,seed,point)
                signed_rows(utility,p,mode,role,f,seed,0,point,delta)
        print("axial and angular audit",role,seed,f,flush=True)
    data = with_columns(pd.DataFrame(rows))
    k = ["scope","file","boundary","rate","arm"]
    assert not data.duplicated(k+["lead"]).any() and data.groupby(k).lead.nunique().eq(20).all()
    data.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(sums).to_csv(out/"projection_oracles.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(utility).to_csv(out/"signed_utility.csv.gz",index=False,compression=GZIP)
    write(out/"fits.json",learned)
    save_receipt(out,"receipt.json",code=sha_file(__file__),role=role,seed=seed,source_medium=medium,
                 protocols={"native":sha_file(RECORD/"receipt.json"),"fine":sha_file(FINE/"receipt.json"),
                            "direction":sha_file(ROOT/"predictors"/str(seed)/"receipt.json")},
                 oracle_uses_targets_only_offline=True,new_native_denoises=0,new_confirmation_opened=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role",choices=MEDIA,default="measured")
    parser.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    args = parser.parse_args()
    configure()
    run(args.role,args.seed)
