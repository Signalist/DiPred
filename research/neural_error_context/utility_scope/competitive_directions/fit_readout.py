"""Matched learned projection trial in a fixed legal competitive-centre subspace."""
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
import torch
from torch import nn

from fit_probe import FILE, GROUP, SampleWindows, relative_energy, retained
from kinematics_data import device, digest
from readout_data import CENTERS, FIT, VALID, frozen_state, load_data
from score_directions import COMPARISONS, HERE


class LocalReadout(nn.Sequential):
    def __init__(self, width):
        super().__init__(nn.Conv2d(width,32,1), nn.SiLU(),
                         nn.Conv2d(32,32,3,padding=1), nn.SiLU(), nn.Conv2d(32,2,1))
        nn.init.zeros_(self[-1].weight)
        nn.init.zeros_(self[-1].bias)

    def forward(self, feature, scale):
        return super().forward(feature.movedim(-1,1).contiguous()).movedim(1,-1).tanh()*scale[...,None]


def combine(name, roles, data):
    cols = ["feat","scale","target","norm","risk"]
    return {k:torch.cat([data[r][f"{name}_{k}"] for r in roles]).cuda() for k in cols}


def rows(roles, data):
    return pd.DataFrame([meta for role in roles for meta in data[role]["meta"]])


def outputs(net, field, ids, axis):
    energy = field["norm"][ids][...,[0,axis]]
    truth = field["target"][ids][...,[0,axis]]
    amplitudes = net(field["feat"][ids],field["scale"][ids])
    delta = (amplitudes.square()*energy-2*amplitudes*truth).sum(-1).mean((1,2))
    return delta, amplitudes


@torch.no_grad()
def validate(net, va, meta, ids, axis):
    net.eval()
    data = []
    for i in range(0,len(ids),24):
        q = ids[i:i+24]
        d, _ = outputs(net,va,q,axis)
        data.extend((va["risk"][q]+d).cpu().numpy())
    return relative_energy(data,meta.iloc[ids])


def fit(center,scope,arm,seed,steps,tr,va,train,valid,identities):
    name = f"{center}_{arm}_{seed}_{steps}"
    out = HERE/f"fit_{scope}"
    out.mkdir(exist_ok=True)
    torch.manual_seed(seed)
    fit_ids, val_ids = (retained(frame,scope) for frame in (train,valid))
    group = train.iloc[fit_ids].groupby(FILE).prior.mean().groupby(level=[0,1,2]).mean().to_dict()
    risk = torch.tensor([max(group.get(grouping,1.),1e-10)
                         for grouping in train[GROUP].itertuples(index=False,name=None)],
                        device="cuda",dtype=torch.float32)
    sample = SampleWindows(train,fit_ids,seed)
    model = LocalReadout(tr["feat"].shape[-1]).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.0015,weight_decay=.0005)
    axis = COMPARISONS.index(arm)+1
    best = float("inf")
    metrics = []
    sampling = hashlib.sha256()
    p = out/f"{name}.pt"
    for step in range(steps+1):
        row = dict(step=step)
        if step % 150 == 0:
            mse = validate(model,va,valid,val_ids,axis)
            row["validation_rel_log_mse"] = mse
            if mse < best:
                best,selected = mse,step
                torch.save(dict(weights=model.state_dict(),width=len(tr["feat"][0,0,0]),seed=seed,
                                arm=arm,center=center,params=sum(q.numel() for q in model.parameters())),p)
            print(scope,center,arm,step,round(mse,7),flush=True)
        if step < steps:
            model.train()
            sample_ids = sample.draw()
            sampling.update(sample_ids.tobytes())
            delta, amplitudes = outputs(model,tr,sample_ids,axis)
            loss = (delta/risk[sample_ids]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            n = torch.nn.utils.clip_grad_norm_(model.parameters(),3)
            assert torch.isfinite(n)
            row.update(training_mse=float((tr["risk"][sample_ids]+delta).mean()),
                       scaled_excess_loss=float(loss), coefficient_rms=float(amplitudes.square().mean().sqrt()),
                       first_gradient=float(model[0].weight.grad.norm()), grad_norm=float(n))
            opt.step()
        metrics.append(row)
    assert metrics[0]["coefficient_rms"] == 0 and max(q["first_gradient"] for q in metrics[1:6]) > 0
    pd.DataFrame(metrics).to_csv(out/f"{name}_training.csv",index=False)
    p.with_suffix(".json").write_text(json.dumps(dict(code=digest(__import__("pathlib").Path(__file__)),
        datasets=identities,weights=digest(p),fit=len(fit_ids),validation=len(val_ids),steps=steps,
        selected=selected,scope=scope,center=center,seed=seed,arm=arm,sampler=sampling.hexdigest()),indent=2)+"\n")


def run(scopes,centers,seed,steps):
    device()
    torch.backends.cuda.matmul.allow_tf32 = False
    model = frozen_state()
    data = {r: load_data(r,model) for r in FIT+VALID}
    receipts = {r:p["identity"] for r,p in data.items()}
    train,valid = (rows(r,data) for r in (FIT,VALID))
    for name in centers:
        tr,va = (combine(name,roles,data) for roles in (FIT,VALID))
        ids_tr = train.assign(prior=tr["risk"].cpu().numpy())
        ids_va = valid.assign(prior=va["risk"].cpu().numpy())
        for scope in scopes:
            for arm in COMPARISONS:
                fit(name,scope,arm,seed,steps,tr,va,ids_tr,ids_va,receipts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scopes",nargs="+",choices=("all","cylinder_high"),default=("all","cylinder_high"))
    p.add_argument("--centers",nargs="+",choices=CENTERS,default=CENTERS)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--steps",type=int,default=1200)
    a = p.parse_args()
    run(a.scopes,a.centers,a.seed,a.steps)
