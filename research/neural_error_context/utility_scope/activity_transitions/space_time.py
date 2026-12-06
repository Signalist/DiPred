"""Diagnose availability of spatial modes and the role of their time coefficients."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from issue_panel import HERE, RESULT, load_panel
from kinematics_data import device, digest
from oracle_panel import ANCHORS, metrics


FAMILIES = ("history","native","displaced")
TREATMENTS = ("fixed_time","free_time")


def patch(x):
    n = len(x)
    return x.reshape(n,2,20,4,8,4,16).permute(0,3,5,2,1,4,6).flatten(4).double()


def restore(value):
    n = len(value)
    return value.reshape(n,4,4,20,2,8,16).permute(0,4,3,1,5,2,6).reshape(n,2,20,32,64).float()


def observed_modes(field,base=None):
    v = field-field.mean(-2,keepdim=True)
    if base is not None:
        v = v-(v@base.transpose(-2,-1))@base
    moment = v@v.transpose(-2,-1)
    z,e = torch.linalg.eigh(moment)
    keep = z>torch.maximum(1e-7*z[...,-1:],z.new_tensor(1e-16))
    shape = (e.transpose(-2,-1)@v)/z.clamp_min(1e-18).sqrt().unsqueeze(-1)
    use = keep.flip(-1)[...,:2]
    return shape.flip(-2)[...,:2,:]*use.unsqueeze(-1),use


def modes(h,x,n):
    shared,used = observed_modes(patch(x))
    values = {}
    for k,field in zip(FAMILIES,(h,n,n.roll((8,16),dims=(-2,-1)))):
        values[k] = observed_modes(patch(field),base=shared)
    same = torch.stack([m for _,m in values.values()]).all(0)
    return {k:torch.cat((shared,v*same.unsqueeze(-1)),dim=-2) for k,(v,_) in values.items()},(used.sum(-1)+same.sum(-1))


def moves(base,centre,error):
    rhs = error@base.transpose(-2,-1)
    coef = centre@base.transpose(-2,-1)
    coef = coef-coef.mean(-2,keepdim=True)
    rhs = rhs-rhs.mean(-2,keepdim=True)
    ratio = (rhs*coef).sum(-2,keepdim=True)/coef.square().sum(-2,keepdim=True).clamp_min(1e-14)
    return {"fixed_time":restore((ratio*coef)@base),"free_time":restore(rhs@base)}


@torch.inference_mode()
def evaluate(table,data):
    rows = []
    names = ("mse","dynamic","mean","lag1","lag4","late5")
    for start in range(0,len(table),8):
        sl = slice(start,start+8)
        x,h,q,y = (data[k][sl] for k in ("x","strong_state_history","native","y"))
        shaped,active = modes(h,x,q)
        rank = active.float().mean((1,2))
        for a in ANCHORS:
            c = data[a][sl]
            error = y-c
            frozen = metrics(error)
            for k,m in shaped.items():
                for rule,d in moves(m,patch(c),patch(error)).items():
                    assert d.mean(2).abs().max()<1e-6
                    physical = metrics(error-d)
                    assert (physical[:,0]-frozen[:,0]).max()<1e-7
                    assert (physical[:,2]-frozen[:,2]).abs().max()<1e-7
                    s = torch.cat((physical,frozen[:,:2],rank[:,None]),dim=1).tolist()
                    columns = [*names,"fixed_mse","fixed_dynamic","rank"]
                    rows.extend(dict(row,anchor=a,bank=k,reduction=rule,**dict(zip(columns,v)))
                                for row,v in zip(table.iloc[sl].to_dict("records"),s))
    return pd.DataFrame(rows)


def summarize(table):
    vals = ["mse","dynamic","mean","lag1","lag4","late5","fixed_mse","fixed_dynamic","rank"]
    k = ["phase","domain","file","stratum","anchor","bank","reduction"]
    file = table.groupby(k)[vals].mean().reset_index()
    file.to_csv(RESULT/"mode_files.csv",index=False)
    out = []
    for (phase,d,anchor,state),f in file.groupby(["phase","domain","anchor","stratum"]):
        for score,fixed in (("mse","fixed_mse"),("dynamic","fixed_dynamic"),("lag4","lag4")):
            tab = f.pivot(index="file",columns=["bank","reduction"],values=score)
            ans = f[f.reduction.eq("fixed_time")&f.bank.eq("history")].set_index("file").reindex(tab.index)
            draw = np.random.default_rng(416).integers(len(tab),size=(4000,len(tab)))
            for mode,rule in tab.columns:
                references = {"fixed":ans[fixed].to_numpy()} if score in ("mse","dynamic") else {}
                if rule=="free_time":
                    references["fixed_time"] = tab[(mode,"fixed_time")].to_numpy()
                if mode=="native":
                    references["history"] = tab[("history",rule)].to_numpy()
                    references["displaced"] = tab[("displaced",rule)].to_numpy()
                for ref,b in references.items():
                    a = tab[(mode,rule)].to_numpy()
                    bound = 100*(1-a[draw].mean(axis=1)/b[draw].mean(axis=1))
                    lo,hi = np.quantile(bound,[.025,.975])
                    out.append(dict(phase=phase,domain=d,anchor=anchor,stratum=state,metric=score,bank=mode,reduction=rule,
                                    reference=ref,files=len(tab),gain=100*(1-a.mean()/b.mean()),lower=lo,upper=hi))
    return pd.DataFrame(out)


def main():
    device()
    table,data,origin = load_panel()
    score = evaluate(table,data)
    assert len(score)==len(table)*12
    score.to_csv(RESULT/"mode_windows.csv.gz",index=False)
    summarize(score).to_csv(RESULT/"mode_contrasts.csv",index=False)
    (RESULT/"mode_analysis.json").write_text(json.dumps(dict(
        code=digest(Path(__file__)),cache=origin["cache_sha"],windows=len(table),rows=len(score),new_denoises=0,
        basis_from_legal_fields_only=True,truth_for_hindsight_only=True,confirmation_opened=0,
    ),indent=2)+"\n")
    print("Separated existing spatial shapes, their amplitude, and free temporal projection on the frozen panel.")


if __name__=="__main__":
    main()
