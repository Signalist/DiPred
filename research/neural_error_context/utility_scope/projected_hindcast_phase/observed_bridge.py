"""Measure short-replay timing and distinguish imperfect keys from failed transfer."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired
from episode_data import Support
from fit_modal import weights
from history_basis import native_defaults
from kinematics_data import device, digest
from local_data import load_pool
from modal_model import coordinates
from projected_phase import gather_order, lookup, recenter, select, slices, weighting
from readout_data import FIT, VALID
from space_time import observed_modes


HERE = Path(__file__).resolve().parent
OUT = HERE / "bridge"
ARMS = ("aligned", "mistimed", "motion", "true_aligned", "true_mistimed")
CAUSAL = ARMS[:3]
TASKS = ("observed_replay", "actual_future")
FEATURES = ["mse","dynamic","lag1","first","last","energy","dot","target_dynamic","best_scale"]
KEYS = ["role","domain","file","rate","stratum","task","fit_task","arm"]


def parts(v):
    n,_,t,_,_ = v.shape
    return v.reshape(n,2,t,4,8,4,16).permute(0,3,5,2,1,4,6).flatten(4).double()


def project_set(x,errors):
    observed,_ = observed_modes(parts(x[:, :, :16]))
    additional,_ = observed_modes(parts(errors),base=observed)
    return torch.cat((observed,additional),dim=-2)


def physical(z):
    n = len(z)
    return z.reshape(n,4,4,4,2,8,16).permute(0,4,3,1,5,2,6).reshape(n,2,4,32,64).float()


def relative(v,last,basis):
    return coordinates(v.double()-last.double(),basis)


def deltas(y):
    return y-torch.cat((torch.zeros_like(y[...,:1,:]),y[...,:-1,:]),dim=-2)


def bridge_design(x,c,y,base_phase,support,scrambled,basis,task):
    queries = {
        "observed_replay": (base_phase,x[:,:,16:],x[:,:,15:16]),
        "actual_future": (c[:,:,:4],y[:,:,:4],x[:,:,-1:]),
    }
    c,y,last = queries[task]
    issued, true = (relative(v,last,basis) for v in (c,y))
    support_observed = x[:,:,8:16].double()
    support_origin = x[:,:,[7,11]].double().repeat_interleave(4,dim=2)
    key = coordinates(support_observed-support_origin,basis)
    key_change = coordinates(support_observed-x[:,:,7:15].double(),basis)
    curve = x.new_tensor([-1.,-1/3,1/3,1.],dtype=torch.float64)[None,None,None,:,None]

    def analog(query,error):
        motion = lookup(deltas(query),key_change)
        position = lookup(query,key)
        a = (1.4*motion+.7*position).softmax(-1)@recenter(error)
        b = (2.1*motion).softmax(-1)@recenter(error)
        drift = error[...,4:,:].mean(-2,keepdim=True)-error[...,:4,:].mean(-2,keepdim=True)
        s = torch.stack([recenter(a),recenter(b),curve*drift,recenter(issued)],-1)
        return torch.cat((s,s*curve.unsqueeze(-1)),dim=-1)

    return {
        "aligned": analog(issued,support),
        "mistimed": analog(issued,scrambled),
        "motion": analog(issued,key_change),
        "true_aligned": analog(true,support),
        "true_mistimed": analog(true,scrambled),
    }, c, y


def designs(pool,part,helper):
    x,c,y = (pool[k][part] for k in ("x","combo","y"))
    history = [helper.forecasts(x[:, :, :cut].contiguous())[0] for cut in (8,12,16)]
    e = x[:,:,8:16] - torch.cat(history[:2],dim=2)
    basis = project_set(x,e)
    support = coordinates(e.double(),basis)
    order = gather_order(x[:,:,:16])[:,:8,None]
    scrambled = support.gather(-2,order[:,None,None].expand_as(support))
    return {k:bridge_design(x,c,y,history[-1],support,scrambled,basis,k) for k in TASKS},basis


@torch.inference_mode()
def train(inputs,indexes,helper):
    common = weights(inputs[0],indexes[0])
    whole = {}
    for data,index,mass in zip(inputs,indexes,(.6,.4)):
        w = weighting(index,common,mass)
        for s in slices(len(index),batch=24):
            task,basis = designs(data,s,helper)
            for name,(design,c,y) in task.items():
                response = recenter(coordinates((y-c).double(),basis)).flatten(1)
                for arm,value in design.items():
                    v = value.flatten(1,-2)
                    a = v.transpose(1,2)
                    p = a.new_tensor(w[s])[:,None,None]
                    xx = ((a@v)*p).sum(0)
                    xy = ((a@response.unsqueeze(-1))*p).sum(0)
                    before = whole.get((name,arm),(0,0))
                    whole[name,arm] = (before[0]+xx,before[1]+xy)
        print("Fit short timing variants on",len(index),"real histories",flush=True)
    result = {}
    for (name,arm),(a,b) in whole.items():
        penalty = .02*a.diag().clamp_min(1e-9).diag()
        result.setdefault(name,{})[arm] = torch.linalg.solve(a+penalty,b).flatten()
    return result


def metrics(d,y,c):
    e = y - c
    z = e - d
    dc = e-e.mean(2,keepdim=True)
    f = z-z.mean(2,keepdim=True)
    mse = lambda v: v.flatten(1).square().mean(1)
    power = mse(d)
    dot = (d*dc).flatten(1).mean(1)
    bound = dot.clamp_min(0).square()/power.clamp_min(1e-20)
    return torch.stack((mse(z),mse(f),mse(z.diff(dim=2)),mse(z[:,:,:1]),mse(z[:,:,-1:]),
                        power,dot,mse(dc),bound),dim=-1).tolist()


@torch.inference_mode()
def evaluate(index,data,readout,helper):
    result = []
    for s in slices(len(index),batch=24):
        tasks,basis = designs(data,s,helper)
        if s.start == 0:
            # Neither changing the observed replay target nor the future target can
            # change any causal feature or the issued-vector columns of the oracle.
            data_check = {k:data[k][s].clone() for k in ("x","combo","y")}
            data_check["x"][:,:,16:] += .031
            data_check["y"] += .031
            after,basis_after = designs(data_check,slice(None),helper)
            assert torch.equal(basis,basis_after)
            for name in TASKS:
                for arm in CAUSAL:
                    # Future issue starts at X20, which was perturbed above.
                    if name == "observed_replay":
                        assert torch.equal(tasks[name][0][arm],after[name][0][arm])
            data_check["x"] = data["x"][s]
            after,_ = designs(data_check,slice(None),helper)
            for arm in CAUSAL:
                assert torch.equal(tasks["actual_future"][0][arm],after["actual_future"][0][arm])
            for name in TASKS:
                fields = tasks[name][0]
                assert torch.equal(fields["aligned"][...,[3,7]],fields["true_aligned"][...,[3,7]])
        tags = index.iloc[s].to_dict("records")
        for task,(query,c,y) in tasks.items():
            for fit_task, fitted in readout.items():
                outputs = {"fixed":torch.zeros_like(c)}
                for a,v in query.items():
                    if a in CAUSAL or fit_task == task:
                        step = physical((v@fitted[a])@basis)
                        step = step-step.mean(2,keepdim=True)
                        assert step.isfinite().all() and step.mean(2).abs().max()<2e-6
                        outputs[a] = step
                for arm,d in outputs.items():
                    result.extend(dict(t,task=task,fit_task=fit_task,arm=arm,
                                       **dict(zip(FEATURES,row))) for t,row in zip(tags,metrics(d,y,c)))
    return pd.DataFrame(result)


def reports(frame,path):
    f = frame.groupby(KEYS)[FEATURES].mean().reset_index()
    f.to_csv(path/"files.csv",index=False)
    out = []
    for key,g in f.groupby(["domain","stratum","task","fit_task"]):
        tags = dict(zip(("domain","stratum","task","fit_task"),key))
        for a,b in (("aligned","fixed"),("aligned","mistimed"),("aligned","motion"),
                    ("true_aligned","fixed"),("true_aligned","true_mistimed"),("true_aligned","aligned")):
            if {a,b} <= set(g.arm):
                for metric in ("mse","dynamic","lag1","first","last"):
                    p = paired(g[g.arm.isin((a,b))],metric,"arm",a,b)
                    out.append(dict(tags,arm=a,reference=b,metric=metric,**p))
    pd.DataFrame(out).to_csv(path/"paired.csv",index=False)


def main(output):
    device()
    native_defaults()
    helper = Support()
    original,i,source = load_pool(FIT)
    activity,j,origins = select("fit")
    fit = train((original,activity),(i,j),helper)
    fit_files = set(zip(i.domain,i.file)) | set(zip(j.domain,j.file))
    del original,activity
    r = dict(code=digest(Path(__file__)),original_train=source,activity_issue=origins["cache_sha"],
             phases={k:{a:v.tolist() for a,v in f.items()} for k,f in fit.items()},
             native_calls=0,confirmation_opened=0,actual_keys_use_future=False,
             true_query_key_results_are_hindsight=True,panels={})
    for panel in ("activity","canonical"):
        if panel == "activity":
            d,index,v = select("development")
            identity = v["cache_sha"]
        else:
            d,index,identity = load_pool(VALID)
            index["stratum"] = "canonical"
        assert fit_files.isdisjoint(zip(index.domain,index.file))
        data = evaluate(index,d,fit,helper)
        assert len(data)==20*len(index)
        path = output/panel
        path.mkdir(parents=True,exist_ok=True)
        data.to_csv(path/"windows.csv.gz",index=False)
        reports(data,path)
        r["panels"][panel] = dict(windows=len(index),score_rows=len(data),cache=identity)
        print("Verified held four-step observed replay and future bridge",panel,len(index),flush=True)
    (output/"receipt.json").write_text(json.dumps(r,indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=OUT)
    main(p.parse_args().output)
