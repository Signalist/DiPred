"""Evaluate within-file discrimination relative to activity and persistence."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from kinematics_data import digest
from utility_data import long_pairs


ENDPOINTS = ("native","ordinary")


def mean_square(x):
    return x.square().mean((1,2,3,4))


def simple_features(data, scale):
    x,h,c,q = (data[k] for k in ("x","h","combo","native"))
    avg = x.mean(2,keepdim=True)
    last = x[:,:,-1:]
    recent, early = x[:,:,-8:],x[:,:,:8]
    own = [mean_square(t) for t in (
        x-avg, last-avg, x.diff(dim=2), recent.diff(dim=2), early.diff(dim=2),
        x[:,:,4:]-x[:,:,:-4], last-x[:,:,-5:-4], last-x[:,:,-9:-8])]
    issued = [mean_square(t) for t in (
        q-h,c-h,q-c,q-last,h-last,c-last,q.diff(dim=2),h.diff(dim=2),c.diff(dim=2))]
    return (torch.stack(own,1)/scale**2).log1p(), (torch.stack(own+issued,1)/scale**2).log1p()


def actual(data, scale):
    y,h,c,q = (data[k] for k in ("y","h","combo","native"))
    fixed = mean_square(h-y).unsqueeze(1)
    err = torch.stack((mean_square(q-y),mean_square(c-y)),1)
    return (fixed-err)/(fixed+err+scale**2),fixed-err


def ridge(table, train, y, validation):
    groups = table.groupby(["domain","file"],dropna=False).file.transform("size").to_numpy()
    domains = table.groupby("domain").file.nunique()
    wt = train.new_tensor(1/(groups*domains.reindex(table.domain).to_numpy()))
    wt = wt/wt.sum()
    mean = (train*wt[:,None]).sum(0)
    std = ((train-mean).square()*wt[:,None]).sum(0).sqrt().clamp_min(1e-6)
    x = (train-mean)/std
    q = (validation-mean)/std
    bias = (y*wt[:,None]).sum(0)
    moment = (x.T*wt)@x
    beta = torch.linalg.solve(moment+.03*torch.eye(len(moment),device=x.device),(x.T*wt)@(y-bias))
    return q@beta+bias,dict(mean=mean.tolist(),deviation=std.tolist(),weight=beta.tolist(),bias=bias.tolist())


@torch.inference_mode()
def compare(train, train_index, validation, val_index, scores, scale, output):
    expected,_ = actual(train,scale)
    test,physical = actual(validation,scale)
    a,b = simple_features(train,scale),simple_features(validation,scale)
    weights = {}
    for i,name in enumerate(("activity","issue_disagreement")):
        score,record = ridge(train_index,a[i],expected,b[i])
        scores[name] = score
        weights[name] = record
    rows = []
    for arm,v in scores.items():
        fields = torch.stack((v,test,physical),dim=-1).cpu().tolist()
        rows.extend(dict(item,arm=arm,candidate=c,predicted=pred,risk=target,physical_gain=physical)
                    for item,pair in zip(val_index.to_dict("records"),fields)
                    for c,(pred,target,physical) in zip(ENDPOINTS,pair))
    pd.DataFrame(rows).to_csv(output/"utility_windows.csv.gz",index=False)
    pairs = pd.DataFrame(long_pairs(val_index,test))
    pairs["reversal"] = pairs.risk_a.gt(0).ne(pairs.risk_b.gt(0))
    pairs["difference"] = pairs.risk_a-pairs.risk_b
    assert pairs.difference.abs().gt(0).all()
    combined = []
    for arm,values in scores.items():
        cv = values.cpu().numpy()
        z = pairs.copy()
        k = pairs.candidate.ne("native").to_numpy(dtype=int)
        z["score_difference"] = cv[z["first"],k]-cv[z["second"],k]
        order = np.sign(z.score_difference*z.difference)
        z["concordance"] = (1+order)/2
        z["arm"] = arm
        combined.append(z)
    pairs = pd.concat(combined,ignore_index=True)
    pairs.to_csv(output/"utility_pairs.csv.gz",index=False)
    reports = []
    for name,q in (("all",pairs),("reversal",pairs[pairs.reversal])):
        byfile = q.groupby(["domain","file","candidate","arm"]).concordance.agg(["mean","size"]).reset_index()
        agg = byfile.groupby(["domain","candidate","arm"]).agg(
            concordance=("mean","mean"),original_files=("file","size"),pairs=("size","sum")).reset_index()
        reports.append(agg.assign(scope=name))
    pd.concat(reports,ignore_index=True).to_csv(output/"utility_order.csv",index=False)
    (output/"utility_probes.json").write_text(json.dumps(dict(
        code=digest(Path(__file__)),fit_windows=len(train_index),held_windows=len(val_index),
        legal_features_only=True,fit_probes=weights,within_file_pairs=len(pairs),new_denoises=0,
    ),indent=2)+"\n")
