"""Audit matched local lag relationships with the already selected residual neighbours."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from analogue import DOMAINS, ID, MODES, OUT
from analyze_alignment import paired
from fit_material import banks, set_device
from kinematics_data import digest
from learned_basis import ANCHOR, BLOCKS, tiles


MEASURES = ("mse","target","predicted","sign_hit")
FILE_KEY = ["panel","role","domain","stratum","rate","file","lag","arm"]


def velocities(x):
    centered = x-x.mean(2,keepdim=True)
    patches = tiles(centered).permute(1,2,0,4,3,5,6).reshape(16,len(x),20,-1)
    return F.normalize(patches,dim=-1,eps=1e-10)


def relation(v,lag):
    return (v[:,:,lag:]*v[:,:,:-lag]).sum(-1)


def hashes(x,y,labels):
    left,right = (t.cpu().contiguous().numpy() for t in (x,y))
    out = labels[["split","domain","file","member","origin","rate"]].copy()
    out["x_sha256"] = [hashlib.sha256(w.tobytes()).hexdigest() for w in left]
    out["y_sha256"] = [hashlib.sha256(w.tobytes()).hexdigest() for w in right]
    dup = out.groupby("x_sha256").split.nunique()
    assert dup.max()==1, "An exact observation is shared between fit and development."
    return out


def skill(g,raw,labels,fit,outdir):
    domain,rate=g[["domain","rate"]].iloc[0]
    target = g.index.to_numpy()
    t = labels[(labels.domain==domain)&(labels.rate==rate)&labels.split.eq("fit")&~labels.same_issue]
    assert not t.empty
    file_ids = [p.index.to_numpy() for _,p in t.groupby("file")]
    collected = []
    cuts = np.cumsum((0,)+BLOCKS)
    for lag,rho in raw.items():
        prior = torch.stack([rho[:,ids].mean(1) for ids in file_ids]).mean(0)
        for b,n in enumerate(BLOCKS):
            leads = np.arange(max(lag,cuts[b]),cuts[b+1])
            if not len(leads):
                continue
            pos = leads-lag
            truth = rho[:,target][:,:,pos]
            same = fit[fit.window.isin(target)&fit.block.eq(b+1)].sort_values(["arm","window","tile"])
            assert same.shape[0]==len(target)*16*len(MODES)
            lookup = {m:same[same.arm.eq(m)] for m in MODES}
            projected = {"unconditional":prior[:,None,pos].expand_as(truth)}
            for m,tab in lookup.items():
                assert np.array_equal(tab.window.to_numpy(),np.repeat(target,16))
                donor = tab[[f"donor{i}" for i in range(1,9)]].to_numpy().reshape(len(target),16,8).transpose(1,0,2)
                index = torch.as_tensor(donor,device="cuda")
                projected[m] = rho[:,:,pos][torch.arange(16,device="cuda")[:,None,None],index].mean(2)
            z = g[list(ID)].loc[g.index.repeat(len(leads))].reset_index(drop=True)
            z["window"] = np.repeat(target,len(leads))
            z["lead"] = np.tile(leads+1,len(target))
            for m,pr in projected.items():
                vals = ((pr-truth).square(),truth,pr,(pr.sign()==truth.sign()).float())
                values = torch.stack([v.mean(0).flatten() for v in vals],dim=-1).cpu().numpy()
                collected.append(pd.concat((z,pd.DataFrame(values,columns=MEASURES)),axis=1).assign(lag=lag,arm=m))
    return pd.concat(collected,ignore_index=True)


@torch.inference_mode()
def run(root):
    set_device()
    d,ix,sources = banks()
    labels = pd.concat([j.assign(split="fit" if k<2 else "development") for k,j in enumerate(ix)],ignore_index=True)
    chosen = labels.domain.isin(DOMAINS).to_numpy()
    labels = labels.loc[chosen].reset_index(drop=True)
    reference = pd.read_csv(root/"windows.csv",low_memory=False)
    for col in ("split","domain","file","member","origin","rate"):
        assert labels[col].astype(str).equals(reference[col].astype(str)),col
    labels["same_issue"] = reference.same_issue
    x,y,simple = [torch.cat([p[k] for p in d])[chosen] for k in ("x","y",ANCHOR)]
    h=hashes(x,y,labels)
    h.to_csv(root/"content_hashes.csv",index_label="window")
    raw = {lag:relation(velocities(y-simple),lag) for lag in (1,4)}
    neighbors = pd.read_csv(root/"neighbors.csv.gz")
    held = labels[labels.split.eq("development")]
    rows = pd.concat([skill(g,raw,labels,neighbors,root) for _,g in held.groupby(["domain","rate"])],ignore_index=True)
    assert len(rows)==len(held)*(19+16)*(len(MODES)+1)
    rows.to_csv(root/"frame_relations.csv.gz",index=False)
    files = rows.groupby(FILE_KEY)[list(MEASURES)].mean().reset_index()
    files.to_csv(root/"frame_relation_files.csv",index=False)
    key=["panel","domain","stratum","rate","lag"]
    output=[]
    for ident,g in files.groupby(key):
        for comparator in (*[m for m in MODES if m!="native_query"],"unconditional"):
            s=paired(g[g.arm.isin(("native_query",comparator))],"mse","arm","native_query",comparator)
            output.append(dict(zip(key,ident),reference=comparator,**s))
    pd.DataFrame(output).to_csv(root/"frame_relation_paired.csv",index=False)
    receipt=dict(code=digest(Path(__file__)), original_receipt=digest(root/"receipt.json"),
                 same_neighbor_ledger=digest(root/"neighbors.csv.gz"),unique_lead_scores=len(rows),
                 fit_development_exact_observation_overlap=0, confirmation_opened=0, new_native_calls=0)
    (root/"frame_relation_receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print("Verified",len(rows),"real lead-pair scores after exact observed-content audit.")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    run(parser.parse_args().out)
