"""Measure what changing Q could represent on Simple's actual histories, before learning its dynamics."""
import argparse
import json

import pandas as pd
import torch

from flow import Native, sha, CHECKPOINT
from .data import Episodes, groups
from .local_pulse_credit import Trajectory
from .patch_coefficient_state import RANK
from .score_patch_coefficients import as_matrix
from .train_signed_field import R, load, partitions


@torch.inference_mode()
def records(native, model, ds, cases):
    samples, uncentered, changes = [], [], []
    with Trajectory(native) as trace:
        for rows in groups(cases,4):
            truth = ds.load(rows,200)
            history = truth[:,:,:20].contiguous()
            for t in range(0,200,20):
                history,raw = trace.issue(model,None,history,t)
                matrix = as_matrix(truth[:,:,t+20:t+40]-raw).double()
                difference = matrix.diff(dim=1)
                uncentered.append((matrix @ matrix.transpose(-2,-1)/128).cpu())
                changes.append((difference @ difference.transpose(-2,-1)/128).cpu())
                samples.extend(dict(file=r["file"],condition=r["re"],origin=r["start"],t=t) for r in rows)
    assert trace.calls==len(cases)*40
    return pd.DataFrame(samples), (torch.cat(uncentered),torch.cat(changes)),trace.calls


def basis(cov):
    return torch.linalg.eigh(cov).eigenvectors[:,:,-RANK:]


def capture(q,cov):
    return ((q.transpose(-2,-1) @ cov) * q.transpose(-2,-1)).sum((-1,-2))


def source_chart(rows,data):
    # Equal weight per source Re, then per file, then per sampled window/origin.
    files = []
    for _,group in rows.groupby("condition"):
        means = [data[ix.index].mean((0,1)) for _,ix in group.groupby("file")]
        files.append(torch.stack(means).mean(0))
    return basis(torch.stack(files).mean(0,keepdim=True))[0]


def score(rows,data,public,kind,role):
    # Precompute in small batches on the GPU. All sample-specific bases below read labels.
    out = []
    for start in range(0,len(rows),48):
        matrix = data[start:start+48].cuda()
        n,t = matrix.shape[:2]
        public_q = public.cuda().expand(n,t,-1,-1)
        first = basis(matrix[:,0])[:,None].expand_as(public_q)
        window = basis(matrix.mean(1))[:,None].expand_as(public_q)
        per_frame = basis(matrix.flatten(0,1)).reshape_as(public_q)
        previous = torch.cat((per_frame[:,:1],per_frame[:,:-1]),1)
        total = matrix.diagonal(dim1=-1,dim2=-2).sum(-1)
        values = torch.stack((total,*[capture(q,matrix) for q in (public_q,first,window,previous,per_frame)]),-1)
        # Omit the first frame, where the first/previous and current oracle coincide by construction.
        values = values[:,1:].mean(1).cpu().numpy()
        small = rows.iloc[start:start+n].copy()
        small["role"] = role
        small["target"] = kind
        small[["total","public","first_truth","window_truth","previous_truth","frame_truth"]] = values
        out.append(small)
    return pd.concat(out,ignore_index=True)


def run(seed):
    native = Native()
    model,ledger = load("simple",seed)
    fit,held = partitions(Episodes("dipred","fit"))
    dev = Episodes("dipred","dev")
    data,counts,charts = [],{},{}
    for role,ds in (("source_fit",fit),("source_selection",held),("development",dev)):
        rows,covs,counts[role] = records(native,model,ds,ds.cases(200,"dev"))
        for target,cov in zip(("physical_residual","frame_change"),covs):
            if role=="source_fit":
                charts[target] = source_chart(rows,cov)
            data.append(score(rows,cov,charts[target],target,role))
    stem = f"patch_basis_capacity_{seed}"
    result = pd.concat(data,ignore_index=True)
    result.to_csv(R/(stem+"_windows.csv.gz"),index=False)
    cols = ["total","public","first_truth","window_truth","previous_truth","frame_truth"]
    stats = result[result.t>=20].groupby(["role","target","condition","file"])[cols].mean()
    means = stats.groupby(level=[0,1,2]).mean().groupby(level=[0,1]).mean()
    fractions = means.div(means.total,axis=0)*100
    fractions.to_csv(R/(stem+"_capture.csv"))
    info = dict(seed=seed,backbone=sha(CHECKPOINT),simple=ledger["weight"],calls=counts,
                fit_files=[x["file"] for x in fit.rows],rank=RANK,
                source_bases={key:q.tolist() for key,q in charts.items()})
    (R/(stem+"_basis.json")).write_text(json.dumps(info,indent=2)+"\n")
    print(fractions.to_string(),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=42)
    run(parser.parse_args().seed)
