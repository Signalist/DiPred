"""Audit arbitrary modal signs and fit a sign-equivariant physical diagnostic."""

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired
from fit_modal import FEATURES, OUT, restore, selected, weights
from history_basis import native_defaults
from issue_panel import HERE
from kinematics_data import device, digest
from local_data import load_pool
from modal_model import center, spaces
from oracle_panel import metrics
from readout_data import FIT, VALID
from space_time import FAMILIES, restore as unpatch


TARGET = HERE/"sign_analysis"


def forecast_metrics(pred,anchor,target):
    e = target-pred
    d = pred-anchor
    return torch.cat((metrics(e),metrics(target-anchor)[:,:2],
                      d.square().flatten(1).mean(-1,keepdim=True),
                      (d*(target-anchor)).flatten(1).mean(-1,keepdim=True)),1).tolist()


def records(cols,base,**tags):
    names = ("mse","dynamic","mean_field","lag1","lag4","late5","fixed","fixed_dynamic","energy","alignment")
    return [dict(r,**tags,**dict(zip(names,f))) for r,f in zip(base,cols)]


@torch.inference_mode()
def sign_test(panel,table,pool):
    net,_ = restore(OUT,"native_temporal")
    draws = list(itertools.product((1.,-1.),repeat=4))
    result = []
    for first in range(0,len(table),10):
        g = slice(first,first+10)
        x,h,c,q,e,y = (pool[k][g] for k in FEATURES)
        basis = spaces(x,h,q)["native"]
        tags = table.iloc[g].to_dict("records")
        fields,modal = [],[]
        for sign in draws:
            changed = basis*basis.new_tensor(sign)[None,None,None,:,None]
            with torch.autocast("cuda",dtype=torch.bfloat16):
                p,d,_ = net(x,h,c,q,e,{"native":changed},use=("ordinary",))
            fields.append(p["ordinary"])
            modal.append(d["ordinary"])
        physical = dict(original=fields[0],all_flipped=fields[-1],sign_average=torch.stack(fields).mean(0))
        m = modal[0]
        energy = m.square().flatten(1).mean(-1).tolist()
        variation = (torch.stack(modal)-m).square().mean((0,2,3,4,5)).tolist()
        for k,v in physical.items():
            tags_ = [dict(r,modal_original_energy=a,modal_sign_effect=b) for r,a,b in zip(tags,energy,variation)]
            result.extend(records(forecast_metrics(v,c,y),tags_,arm=k,panel=panel))
    return pd.DataFrame(result)


def local_coords(field,basis):
    n = len(field)
    x = field.reshape(n,2,20,4,8,4,16).permute(0,3,5,2,1,4,6).flatten(4)
    return x@basis.transpose(-2,-1)


def odd_design(x,h,c,q,basis):
    x,h,c,q = [local_coords(a,basis) for a in (x,h,c,q)]
    last = x[...,-1:,:]
    early = x[...,0:5,:].mean(-2,keepdim=True)
    late = x[...,15:,:].mean(-2,keepdim=True)
    step = torch.cat((last,c[...,:-1,:]),-2)
    unit = (x-late).square().mean((-2,-1),keepdim=True).sqrt().clamp_min(2e-4)
    time = torch.linspace(0,1,20,device=x.device)[None,None,None,:,None,None]
    input = (c-last,h-c,q-c,c-step,(late-early).expand_as(c),
             (last-x[...,15:16,:]).expand_as(c))
    signed = torch.stack([(v/unit).asinh() for v in input],-1)
    activity = unit.unsqueeze(-1).log().clamp(-8,2)
    excess = (q-h).abs().div(unit).asinh().unsqueeze(-1)
    v = torch.cat((signed,signed*time,signed*time.square(),signed*activity,signed*excess),-1)
    return (v-v.mean(-3,keepdim=True))*unit.unsqueeze(-1)


def fit_items(standard,train_index,activity,activity_index):
    unit = weights(standard,train_index)
    result = {}
    for data,idx,mass in ((standard,train_index,.6),(activity,activity_index,.4)):
        a = idx.groupby(["domain","file"]).file.transform("size")
        b = idx.groupby("domain").file.nunique().reindex(idx.domain).to_numpy()
        scale = np.asarray([unit[k] for k in idx.domain])
        weight = (mass/(a.to_numpy()*b*idx.domain.nunique()*scale))
        for i in range(0,len(idx),12):
            sl = slice(i,i+12)
            x,h,c,q,y = (data[k][sl] for k in ("x","h","combo","native","y"))
            for name,m in spaces(x,h,q).items():
                feature = odd_design(x,h,c,q,m).flatten(1,-2).double()
                e = local_coords(y-c,m)
                truth = (e-e.mean(-2,keepdim=True)).reshape(len(x),-1,1).double()
                covar = feature.transpose(1,2)
                g = covar@feature
                rhs = covar@truth
                w = g.new_tensor(weight[sl])[:,None,None]
                a1,b1 = result.get(name,(0,0))
                result[name] = (a1+(g*w).sum(0),b1+(rhs*w).sum(0))
    out = {}
    for key,(a,b) in result.items():
        penalty = .02*a.diag().clamp_min(1e-8).diag()
        out[key] = torch.linalg.solve(a+penalty,b).flatten().float()
        assert out[key].isfinite().all()
    return out,unit


@torch.inference_mode()
def ridge_test(panel,table,data,fit):
    result = []
    for off in range(0,len(table),10):
        sl = slice(off,off+10)
        x,h,c,q,y = (data[k][sl] for k in ("x","h","combo","native","y"))
        tags = table.iloc[sl].to_dict("records")
        result.extend(records(forecast_metrics(c,c,y),tags,arm="fixed",panel=panel))
        for name,unit in spaces(x,h,q).items():
            value = odd_design(x,h,c,q,unit)@fit[name]
            flipped = -unit
            other = odd_design(x,h,c,q,flipped)@fit[name]
            d,f = center(unpatch(value@unit)),center(unpatch(other@flipped))
            assert torch.equal(d,f) or (d-f).abs().max()<1e-6
            assert d.mean(2).abs().max()<1e-6
            result.extend(records(forecast_metrics(c+d,c,y),tags,arm=name,panel=panel))
    return pd.DataFrame(result)


def summaries(data,ref,out):
    k = ["panel","stratum","role","domain","file","rate","arm"]
    scores = ["mse","dynamic","lag1","lag4","late5"]
    f = data.groupby(k)[scores].mean().reset_index()
    result = []
    for (panel,d,state),group in f.groupby(["panel","domain","stratum"]):
        for arm in sorted(set(group.arm)-{ref}):
            for metric in scores:
                p = paired(group[group.arm.isin((arm,ref))],metric,"arm",arm,ref)
                result.append(dict(panel=panel,domain=d,stratum=state,arm=arm,reference=ref,metric=metric,**p))
    f.to_csv(out/"files.csv",index=False)
    pd.DataFrame(result).to_csv(out/"paired.csv",index=False)


@torch.inference_mode()
def main():
    device()
    native_defaults()
    old,train,source = load_pool(FIT)
    idx,pool,act = selected("fit")
    coeff,variance = fit_items(old,train,pool,idx)
    del old,pool
    here = TARGET
    here.mkdir(exist_ok=True)
    a,b,r = selected("development")
    d,v,incoming = load_pool(VALID)
    v["stratum"] = "canonical"
    sign_data = pd.concat((sign_test("activity",a,b),sign_test("canonical",v,d)),ignore_index=True)
    sign_root = here/"same_weight"
    sign_root.mkdir(exist_ok=True)
    sign_data.to_csv(sign_root/"windows.csv.gz",index=False)
    summaries(sign_data,"original",sign_root)
    small = pd.concat((ridge_test("activity",a,b,coeff),ridge_test("canonical",v,d,coeff)),ignore_index=True)
    fit = here/"odd_ridge"
    fit.mkdir(exist_ok=True)
    small.to_csv(fit/"windows.csv.gz",index=False)
    summaries(small,"fixed",fit)
    (here/"receipt.json").write_text(json.dumps(dict(
        code=digest(Path(__file__)),training=source,activity=act["cache_sha"],validation=incoming,scales=variance,
        signed_ridge={k:v.tolist() for k,v in coeff.items()},native_calls=0,confirmation_opened=0,
        odd_readout_sign_flip_check=True,
    ),indent=2)+"\n")
    print("Audited identical-subspace sign flips and fit an invariant physical readout.",flush=True)


if __name__=="__main__":
    main()
