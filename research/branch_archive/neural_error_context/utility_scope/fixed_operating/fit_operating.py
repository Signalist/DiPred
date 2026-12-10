"""Source-only training of fixed-condition, matching-capacity coefficient readouts."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from operating_data import HERE, TRAIN, VALID, ARMS, CONTROLS, DIRECTIONS, extract
from fit_state import device
from state_data import file_hash

KEYS = ["role","domain","file","member","origin","rate"]
STRATUM = ["role","domain","rate"]
METRICS = ("mse","dynamic","mean_field","lag1","lag4")

class Readout(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(16,32), nn.SiLU(),nn.Linear(32,32),nn.SiLU(),nn.Linear(32,1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self,x):
        return self.net(x).tanh().squeeze(-1)

def meta(roles,data):
    table = pd.concat([pd.DataFrame(data[r]["meta"]).assign(role=r) for r in roles],ignore_index=True)
    if "member" not in table:
        table["member"] = 0
    table["member"] = table.member.fillna(0).astype(int)
    assert not table.duplicated(KEYS).any()
    table["condition"] = table.group.astype(str)
    ix = table.domain.eq("numerical_controlled_cylinder")
    code = table.loc[ix,"file"].str.extract(r"^(\d+)_(\d+\.\d+)\.h5$")
    assert code.notna().all().all() and (code[0]==table.loc[ix,"condition"]).all()
    table.loc[ix,"reynolds_number"] = code[0].astype(int)
    table.loc[ix,"forcing_hz"] = code[1].astype(float)
    return table

def assemble(roles,data,device_name="cuda"):
    g = meta(roles,data)
    p = [torch.cat([data[r][k] for r in roles]).to(device_name) for k in ("cues","moments")]
    return g,p

def sampling(a, hazard):
    files = a.domain + "/" + a.file
    domains = a.domain
    sizes = files.map(files.value_counts()).to_numpy()
    cases = domains.map(a[["domain","file"]].drop_duplicates().domain.value_counts()).to_numpy()
    weights = 1/(sizes*cases)
    b = pd.Series(hazard)
    scales = b.groupby(files).mean().groupby(a.groupby(files).domain.first()).mean()
    return (weights/weights.sum(), a.domain.map(scales).to_numpy())

def loss(m,w):
    axes = (None,)*(m.ndim-2)
    e = w[(slice(None),)+axes]
    b,g,a = m.unbind(1)
    return b+e.square()*g-2*e*a

def risk(ms,base,rows):
    e = rows.assign(e=ms,base=base)
    by = e.groupby(STRATUM+["file"])[["e","base"]].mean().groupby(level=[0,1,2]).mean()
    return float(np.log(by.e/by.base).mean())

def fixed_group(train, mu, va):
    temp = train.assign(en=mu[:,1],dot=mu[:,2])
    g = temp.groupby(["domain","rate","file"])[["en","dot"]].mean().groupby(level=[0,1]).mean()
    weights = (g["dot"]/g.en.clip(lower=1e-15)).clip(-1,1)
    global_weight = float(np.clip(mu[:,2].mean()/max(mu[:,1].mean(),1e-15),-1,1))
    return np.array([weights.get((r.domain,r.rate),global_weight) for r in va.itertuples()]), weights

def training(budget,seed):
    device()
    d = {r:extract(r) for r in TRAIN+VALID}
    train,(x,m) = assemble(TRAIN,d)
    va,(v,n) = assemble(VALID,d)
    forbidden = set(zip(va.domain,va.condition))
    keep = np.array([(a,b) not in forbidden for a,b in zip(train.domain,train.condition)])
    train.assign(eligible=keep).to_csv(HERE/"training_scope.csv.gz",index=False)
    tx,tm = x[keep],m[keep]
    train = train[keep].reset_index(drop=True)
    baseline = tm[:,0,0,0].mean(-1).cpu().numpy()
    weight,scale = sampling(train,baseline)
    scale = torch.as_tensor(scale,dtype=torch.float32,device="cuda")
    scales = dict(excluded=int((~keep).sum()),train=len(train), validation=len(va))
    print(scales,flush=True)
    chosen={};results=[]
    for j,arm in enumerate(ARMS):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = Readout().cuda()
        opt = torch.optim.AdamW(net.parameters(),lr=.001)
        xv,mv = tx[:,j], tm[:,j,:,0].mean(-1)
        vv,nv = v[:,j], n[:,j,:,0].mean(-1)
        avg = xv.mean(0)
        std = xv.std(0,unbiased=False).clamp_min(1e-4)
        xv = ((xv-avg)/std).clamp(-8,8)
        vv = ((vv-avg)/std).clamp(-8,8)
        const, by_group = fixed_group(train,mv.cpu().numpy(),va)
        constant = torch.as_tensor(const,dtype=torch.float32,device="cuda")
        const_arm = "constant_history" if arm=="history" else "constant_native"
        best = math.inf
        logs=[]
        for step in range(budget+1):
            log = {"step":step}
            if step % 150 == 0 or step==budget:
                with torch.no_grad():
                    c = net(vv)
                    allm = loss(nv,c).cpu().numpy()
                    base = nv[:,0].cpu().numpy()
                    z = risk(allm,base,va)
                    if step==0:
                        assert np.array_equal(allm,base)
                    log["selection"] = z
                    if z<best:
                        best = z
                        ck = dict(arm=arm,seed=seed,budget=budget,step=step,score=best,
                                  weights=net.state_dict(),center=avg.cpu(),scale=std.cpu())
                        save = HERE/f"{arm}_{seed}_{budget}.pt"
                        torch.save(ck,save)
                        chosen[arm] = dict(criterion=z,step=step,sha=file_hash(save))
                        best_val = c.detach().cpu().numpy().copy()
            if step<budget:
                idx = rng.choice(len(train),size=24,p=weight,replace=True)
                val = net(xv[idx])
                pred = loss(mv[idx],val)
                obj = (pred/scale[idx]).mean()
                opt.zero_grad()
                obj.backward()
                early_grad = float(net.net[0].weight.grad.norm())
                if step==1:
                    assert early_grad>0
                grad = float(nn.utils.clip_grad_norm_(net.parameters(),3))
                opt.param_groups[0]["lr"] = .001 if step<budget*2/3 else .00025
                opt.step()
                extra = val.square()*mv[idx,1]
                full = loss(tm[idx,j],val)
                log.update(mse=float(pred.mean()),pred_loss=float(obj),grad=grad,hidden_grad=early_grad,
                           correction_energy=float(extra.mean()),coefficient_variance=float(val.var(unbiased=False)),
                           early5=float(full[:,0,:5].mean()),late5=float(full[:,0,-5:].mean()))
            logs.append(log)
        if arm in ("signed","history"):
            results.append(va[KEYS].assign(arm=const_arm,coefficient=constant.cpu().numpy()))
            by_group.to_csv(HERE/(const_arm+"_fit.csv"))
        results.append(va[KEYS].assign(arm=arm,coefficient=best_val))
        pd.DataFrame(logs).to_csv(HERE/f"{arm}_{seed}_{budget}_training.csv",index=False)
        print(arm,chosen[arm],flush=True)
    pd.concat(results,ignore_index=True).to_csv(HERE/"source_coefficients.csv.gz",index=False)
    deps = [Path(__file__),HERE/"operating_data.py",*[HERE/f"{r}_identity.json" for r in TRAIN+VALID]]
    receipt = dict(**scales, seed=seed,budget=budget,parameters=sum(p.numel() for p in net.parameters()),
                   sampled_windows_per_update=24,selected=chosen,
                   identities={f.name:file_hash(f) for f in deps})
    (HERE/"fit_identity.json").write_text(json.dumps(receipt,indent=2)+"\n")

if __name__ == "__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--budget",type=int,default=900)
    a.add_argument("--seed",type=int,default=42)
    args=a.parse_args()
    training(args.budget,args.seed)
