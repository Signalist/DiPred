"""Rank-matched dynamic correction limits for native and history-only fields."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from issue_panel import BANK, RESULT, load_panel
from kinematics_data import device, digest


ANCHORS = ("strong_state_history","ordinary_logit")
DIMENSIONS = (2,20,32,64)
BAND = ("full20","block5")


def patch(x,block):
    n = len(x)
    y = x.reshape(n,2,20//block,block,4,8,4,16)
    y = y-y.mean(3,keepdim=True)
    return y.permute(0,2,4,6,1,3,5,7).flatten(4)


def unpatch(x,block):
    n = len(x)
    return x.reshape(n,20//block,4,4,2,block,8,16).permute(0,4,1,5,2,6,3,7).reshape(n,*DIMENSIONS)


def eigenspace(array):
    m = torch.stack(array,-2).double()
    energy = m.square().sum(-1,keepdim=True).sqrt()
    unit = torch.where(energy>1e-10,m/energy.clamp_min(1e-10),0)
    values,vectors = torch.linalg.eigh(unit@unit.transpose(-2,-1))
    use = values > torch.maximum(values[...,-1:]*1e-6,values.new_tensor(1e-10))
    basis = vectors.transpose(-2,-1)@unit
    basis = (basis/values.clamp_min(1e-12).sqrt().unsqueeze(-1)).flip(-2)
    return basis,use.sum(-1)


def projection(basis,rank,error,block):
    shape = torch.arange(basis.shape[-2],device=error.device)
    live = shape<rank.unsqueeze(-1)
    residual = patch(error,block).double()
    coefficient = (basis@residual.unsqueeze(-1)).squeeze(-1)*live
    tiled = (basis.transpose(-2,-1)@coefficient.unsqueeze(-1)).squeeze(-1)
    step = unpatch(tiled,block).float()
    assert step.mean(2).abs().max()<1e-6
    return step


def metrics(v):
    mean = v.mean(2,keepdim=True)
    return torch.stack((v.square().flatten(1).mean(-1),(v-mean).square().flatten(1).mean(-1),
                        mean.square().flatten(1).mean(-1),v.diff(dim=2).square().flatten(1).mean(-1),
                        (v[:,:,4:]-v[:,:,:-4]).square().flatten(1).mean(-1),
                        v[:,:,15:].square().flatten(1).mean(-1)),dim=1)


@torch.inference_mode()
def evaluate(table,pool):
    rows = []
    names = ("mse","dynamic","mean_field","lag1","lag4","late5")
    for off in range(0,len(table),10):
        sl = slice(off,off+10)
        for a in ANCHORS:
            centre = pool[a][sl]
            e = pool["y"][sl]-centre
            fixed = metrics(e)
            for block,scale in zip((20,5),BAND):
                bank = {"history":[patch(pool[k][sl]-centre,block) for k in BANK],
                        "native":[patch(pool[k][sl]-centre,block) for k in ("native","strong_direct")]}
                space = {mode:eigenspace(values) for mode,values in bank.items()}
                rank = torch.minimum(space["history"][1],space["native"][1]).clamp(max=2)
                active = rank.float().flatten(1).mean(-1)
                candidates = {name:projection(value[0],rank,e,block) for name,value in space.items()}
                candidates["zero"] = torch.zeros_like(e)
                for mode,d in candidates.items():
                    norm = d.square().flatten(1).mean(-1)
                    prod = (d*e).flatten(1).mean(-1)
                    q = metrics(e-d)
                    assert (q[:,0]-fixed[:,0]).max()<1e-7
                    assert (q[:,2]-fixed[:,2]).abs().max()<1e-7
                    keys = [*names,"energy","alignment","mean_active_rank"]
                    result = torch.cat((q,norm[:,None],prod[:,None],active[:,None]),1).tolist()
                    rows.extend(dict(row,anchor=a,basis=mode,scale=scale,**dict(zip(keys,values)))
                                for row,values in zip(table.iloc[sl].to_dict("records"),result))
    return pd.DataFrame(rows)


def contrasts(file):
    cases = []
    for (phase,domain,anchor,scale),group in file.groupby(["phase","domain","anchor","scale"]):
        for metric in ("mse","dynamic","lag1","lag4","late5"):
            tab = group.pivot(index="file",columns=["stratum","basis"],values=metric)
            n = len(tab)
            picks = np.random.default_rng(4022).integers(n,size=(4000,n))
            for family,ref in (("history","zero"),("native","zero"),("native","history")):
                summary = {}
                for state in ("stable","transition"):
                    a,b=[tab[(state,k)].to_numpy() for k in (family,ref)]
                    dist = 100*(1-a[picks].mean(axis=1)/b[picks].mean(axis=1))
                    summary[state] = (100*(1-a.mean()/b.mean()),dist)
                factors = dict(phase=phase,domain=domain,anchor=anchor,scale=scale,family=family,reference=ref,
                               metric=metric,files=n)
                for state,(point,dist) in summary.items():
                    a,b = np.quantile(dist,[.025,.975])
                    cases.append(dict(factors,stratum=state,gain=point,lower=a,upper=b))
                t,s=(summary[k] for k in ("transition","stable"))
                a,b = np.quantile(t[1]-s[1],[.025,.975])
                cases.append(dict(factors,stratum="transition_minus_stable",gain=t[0]-s[0],lower=a,upper=b))
    return pd.DataFrame(cases)


def main(a):
    device()
    table,pool,receipt = load_panel(a.output)
    raw = evaluate(table,pool)
    assert len(raw)==len(table)*12
    raw.to_csv(a.output/"oracles.csv.gz",index=False)
    k = ["phase","domain","file","stratum","anchor","scale","basis"]
    fields = ["mse","dynamic","mean_field","lag1","lag4","late5","energy","alignment","mean_active_rank"]
    points = raw.groupby(k)[fields].mean().reset_index()
    points.to_csv(a.output/"oracle_files.csv",index=False)
    contrasts(points).to_csv(a.output/"oracle_contrasts.csv",index=False)
    (a.output/"oracle.json").write_text(json.dumps(dict(
        code=digest(Path(__file__)),cache=receipt["cache_sha"],physical_windows=len(table),computed_rows=len(raw),
        same_active_rank=True,window_mean_preserved=True,truth_for_oracle_scoring_only=True,new_denoises=0,
    ),indent=2)+"\n")
    print("Scored de-meaned, matched-rank physical bounds on all activity pairs.",flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=RESULT)
    main(p.parse_args())
