"""Test whether ordered, visible patch states predict signed residual differences."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from flow import CHECKPOINT, Native, sha
from .data import Episodes, groups
from .full_residual_train import atomic_save
from .local_pulse_credit import Trajectory
from .parent_innovation_denoising_score import gain_difference
from .patch_coefficient_state import project
from .score_patch_coefficients import as_matrix
from .source_patch_chart import SOURCE_ASSET
from .train_signed_field import R, ROOT, partitions
from .train_source_patch_chart import load

TAG = "patch_signed_change"
WINDOW = 20
LAG = 4
ARMS = ("current", "ordered", "permuted", "measured")
KINDS = ("lag4", "window_mean")
DIMENSIONS = (1, 2, 3, 4)


def coefficients(basis, physical):
    matrix = project(basis, as_matrix(physical))
    return matrix.reshape(len(physical), physical.size(2), 4, 8, 16)


def difference(values):
    return values[:, LAG:] - values[:, :-LAG]


def window_features(raw, extra, history, prefix, previous_extra, previous_error, error):
    # A fixed reference plane stabilizes the large raw velocity levels.
    reference = prefix.mean(1, keepdim=True)
    static = [history.mean(1, keepdim=True)-reference, reference]
    within = [raw[:, LAG:]-reference, difference(raw), extra[:, LAG:], difference(extra)]
    within += [value.expand_as(within[0]) for value in static]
    local = within + [raw[:, :-LAG]-reference, extra[:, :-LAG]]
    ordered = within + [difference(history), difference(previous_extra)]
    # Circular displacement keeps the entire multiset and sign of source messages.
    permuted = within + [value.roll(7, 1) for value in ordered[-2:]]
    measured = within + [difference(history), difference(previous_error)]

    mean = lambda x: x.mean(1, keepdim=True)
    common = [mean(raw)-reference, mean(raw)-mean(history), mean(extra), *static,
              mean(raw[:, 10:])-mean(raw[:, :10])]
    current_mean = common + [mean(raw[:, :10])-reference, mean(extra[:, :10])]
    ordered_mean = common + [mean(history[:, 10:])-mean(history[:, :10]), mean(previous_extra)]
    measured_mean = common + [ordered_mean[-2], mean(previous_error)]
    return (
        (dict(zip(ARMS, (local, ordered, permuted, measured))), difference(error)),
        (dict(current=current_mean, ordered=ordered_mean, measured=measured_mean), mean(error)-mean(previous_error)),
    )


def shuffled_peer(rows):
    partner = np.arange(len(rows))
    for _, g in rows.groupby(["condition", "t"]):
        order = g.sort_values(["origin", "file"]).index.to_numpy()
        # This matches regime and advance, with one independent trajectory start.
        assert len(order) > 1 and len(g[["file","origin"]].drop_duplicates()) == len(order)
        partner[order] = np.roll(order, 1)
    return torch.as_tensor(partner, device="cuda")


def starts(ds, role, seed):
    if role in ("source_held_re", "development"):
        return ds.cases(200, "dev")
    cases = []
    for row in ds.rows:
        length = ds.arrays[row["file"]].shape[1]
        split = length-220
        if role == "source_fit":
            # Every 220-frame training crop ends before the reserved tail begins.
            rng = np.random.default_rng(seed+sum(map(ord,row["file"])))
            edges = np.linspace(0,split-220+1,4,dtype=int)
            indices = [int(rng.integers(a,b)) for a,b in zip(edges[:-1],edges[1:])]
        else:
            indices = [split]
        cases.extend(dict(row,start=start) for start in indices)
    return cases


@torch.inference_mode()
def collect(native, model, ds, cases):
    basis = model.basis.double().view(1,1,32,4)
    rows, inputs, targets, anchors = [], {k: {a: [] for a in ARMS} for k in KINDS}, {k: [] for k in KINDS}, []
    with Trajectory(native) as trace:
        for batch in groups(cases,4):
            truth = ds.load(batch,200)
            prefix = truth[:,:,:WINDOW].contiguous()
            history = prefix
            coord = lambda field: coefficients(basis, field.double()).float()
            initial = coord(prefix)
            previous_extra,previous_error = torch.zeros_like(initial), torch.zeros_like(initial)
            for t in range(0,200,WINDOW):
                release,raw = trace.issue(model,None,history,t)
                extra = coord(release-raw)
                error = coord(truth[:,:,t+WINDOW:t+2*WINDOW]-release)
                if t:
                    # Only these two adjacent windows enter the offline labels.
                    batches = window_features(coord(raw),extra,coord(history),initial,previous_extra,previous_error,error)
                    for kind,(features,y) in zip(KINDS,batches):
                        for arm,x in features.items():
                            inputs[kind][arm].append(torch.cat(x,dim=2).cpu())
                        targets[kind].append(y.cpu())
                    anchors.append(torch.stack((difference(extra).square().mean(DIMENSIONS),
                                                (extra.mean(1)-previous_extra.mean(1)).square().mean((1,2,3))),1).cpu())
                    rows.extend(dict(file=row["file"],condition=row["re"],origin=row["start"],t=t) for row in batch)
                history,previous_error,previous_extra = release,error,extra
        assert trace.calls==len(cases)*40
    frame = pd.DataFrame(rows)
    result = {}
    for kind in KINDS:
        x = {a: torch.cat(v) for a,v in inputs[kind].items() if v}
        y = torch.cat(targets[kind])
        # Native-state features in the within-window control stay ordered.
        # With only one target per window, replacement uses another start in the same Re.
        if kind == "window_mean":
            peer = shuffled_peer(frame).cpu()
            x["permuted"] = torch.cat((x["ordered"][:,:,:-8],x["ordered"][peer,:,-8:]),2)
        result[kind]=(x,y)
    return frame,result,torch.cat(anchors),trace.calls


def normalized(x, mean, scale):
    return ((x-mean)/scale).clamp(-12,12)


def data_shape(x):
    return x.flatten(0,1)


class Readout(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Conv2d(32,24,3,padding=1),nn.SiLU(),
                         nn.Conv2d(24,16,3,padding=1),nn.SiLU(),nn.Conv2d(16,4,1))


def fit_readout(x,y,seed,sample):
    torch.manual_seed(seed)
    model=Readout().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    rate=torch.optim.lr_scheduler.CosineAnnealingLR(opt,len(sample),eta_min=.00005)
    reduce=(0,1,3,4)
    mu=x.mean(reduce,keepdim=True).cuda()
    scale=x.std(reduce,keepdim=True).clamp_min(1.e-6).cuda()
    unit=y.square().mean().sqrt().cuda()
    for choices in sample:
        window,lead=choices
        image=normalized(x[window,lead].cuda()[:,None],mu,scale).squeeze(1)
        target=y[window,lead].cuda()/unit
        opt.zero_grad(set_to_none=True)
        F.mse_loss(model(image),target).backward()
        opt.step()
        rate.step()
    return model.eval(),mu,scale,unit,opt.state_dict()


@torch.inference_mode()
def evaluate(model,x,y,mu,scale,unit,anchor):
    out=[]
    for i in range(0,len(x),24):
        raw=x[i:i+24].cuda()
        label=y[i:i+24].cuda()
        estimate=model(data_shape(normalized(raw,mu,scale))).unflatten(0,raw.shape[:2])*unit
        den=label.square().mean(DIMENSIONS)
        gained=(2*estimate*label-estimate.square()).mean(DIMENSIONS)
        sign=(estimate.sign()==label.sign()).to(label.dtype)
        out.append(torch.stack((den,gained,(sign*label.square()).mean(DIMENSIONS),
                                estimate.square().mean(DIMENSIONS),(estimate*label).mean(DIMENSIONS)),1).cpu())
    frame=pd.DataFrame(torch.cat(out).numpy(),columns=("target_energy","gain","correct_sign_energy","estimate_energy","dot"))
    return frame.assign(original_correction_energy=anchor.numpy())


def paired(rows):
    out=[]
    for (role,kind),data in rows.groupby(["role","kind"]):
        group=data.groupby(["condition","file","arm"])[["target_energy","gain","correct_sign_energy","estimate_energy","dot"]].mean()
        mean=group.groupby(level=[0,2]).mean().groupby(level=1).mean()
        common=group.gain.unstack().assign(field_energy=group.target_energy.unstack()["current"],zero=0.)
        for candidate,control in [(arm,"zero") for arm in ARMS]+[("ordered","current"),("ordered","permuted")]:
            result=gain_difference(common,candidate,control)
            denom=mean.loc[candidate]
            out.append(dict(role=role,kind=kind,arm=candidate,control=control,**result,
                            energy_weighted_sign_pct=100*denom.correct_sign_energy/denom.target_energy,
                            cosine=denom["dot"]/(denom.estimate_energy*denom.target_energy)**.5))
    return pd.DataFrame(out)


def run(seed):
    native=Native()
    model,ledger=load("energy_instant",seed)
    fit,held=partitions(Episodes("dipred","fit"))
    dev=Episodes("dipred","dev")
    datasets=dict(source_fit=fit,source_new_origins=fit,source_held_re=held,development=dev)
    bundle={}
    for role,ds in datasets.items():
        bundle[role]=collect(native,model,ds,starts(ds,role,seed))
        print(seed,role,"windows",len(bundle[role][0]),"native evaluations",bundle[role][-1],flush=True)
    train=bundle["source_fit"]
    original=set(zip(train[0].file,train[0].origin))
    for role in ("source_new_origins","source_held_re","development"):
        assert not original.intersection(zip(bundle[role][0].file,bundle[role][0].origin))
    cutoff = bundle["source_new_origins"][0].groupby("file").origin.first()
    assert all(start+220<=cutoff[file] for file,start in original)
    groups=train[0].groupby(["condition","file"]).size()
    fit_weight=np.array([1/(groups[(r.condition,r.file)]*len(groups.loc[r.condition])) for r in train[0].itertuples()])
    rng=np.random.default_rng(1500+seed)
    batch=rng.choice(len(train[0]),(400,48),p=fit_weight/fit_weight.sum())
    results,weights=[],{}
    for j,kind in enumerate(KINDS):
        x,y=train[1][kind]
        sample=list(zip(batch,rng.integers(y.size(1),size=batch.shape)))
        for arm in ARMS:
            net,mu,std,unit,opt=fit_readout(x[arm],y,seed,sample)
            weights[(kind,arm)]=dict(model=net.state_dict(),mu=mu,std=std,unit=unit,optimizer=opt)
            for role,(rows,values,base,_) in bundle.items():
                inputs,target=values[kind]
                stats=evaluate(net,inputs[arm],target,mu,std,unit,base[:,j])
                results.append(pd.concat((rows,stats),axis=1).assign(kind=kind,role=role,arm=arm))
    detail=pd.concat(results,ignore_index=True)
    counts={role:entry[-1] for role,entry in bundle.items()}
    ledger=dict(seed=seed,parent=ledger["weight"],basis=sha(SOURCE_ASSET),native=sha(CHECKPOINT),calls=counts,
                updates=400,batch=48,initial_seed=seed,code=sha(Path(__file__)))
    atomic_save(dict(weights=weights,ledger=ledger,rng=rng.bit_generator.state),ROOT/"weights"/f"{TAG}_{seed}.pt")
    detail.to_csv(R/f"{TAG}_{seed}_windows.csv.gz",index=False)
    table=paired(detail)
    table.to_csv(R/f"{TAG}_{seed}_paired.csv",index=False)
    (R/f"{TAG}_{seed}_audit.json").write_text(json.dumps(ledger,indent=2)+"\n")
    print(table.query('role!="source_fit"').round(4).to_string(index=False),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=42)
    run(parser.parse_args().seed)
