"""Train the common observed-memory architecture in a paired source-only screen."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from differential_data import HERE,TRAIN,VALID,prepare,device,file_hash
from differential_model import ARMS
from field_variants import ALL_ARMS, ANCHOR_ARMS, field, features
from fit_operating import KEYS,STRATUM,meta as registered_meta,sampling

AMP = torch.float16


def data_meta(d, roles):
    return registered_meta(roles,d)


def datasets(roles, data):
    keys = ("hist","memory","issue","history_issue","ridge","history","scale","y")
    return {k:torch.cat([data[r][k] for r in roles]).cuda() for k in keys}


def criterion(base, losses, rows):
    tab = rows.assign(mse=losses, ridge=base)
    g = tab.groupby(STRATUM+["file"])[["mse","ridge"]].mean().groupby(level=[0,1,2]).mean()
    return float(np.log(g.mse/g.ridge).mean())


@torch.inference_mode()
def validate(model, data, rows, base, batch):
    model.eval()
    collect = []
    for start in range(0,len(rows),batch):
        f,y = features(data,slice(start,start+batch),model.arm)
        with torch.autocast(device_type="cuda",dtype=AMP):
            pred, c, d, state = model(*f,details=True)
        exact = (pred-y).square().mean((1,2,3,4))
        collect.append(exact)
    value = torch.cat(collect).cpu().numpy()
    return criterion(base,value,rows),value


def run(arms, seed, budget, batch):
    device()
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    roles = TRAIN+VALID
    d = {r:prepare(r) for r in roles}
    train,valid = [data_meta(d, r) for r in (TRAIN,VALID)]
    train_ids = set(zip(train.domain,train.file))
    holdout_ids = set(zip(valid.domain,valid.file))
    assert not train_ids & holdout_ids
    torch_train,torch_valid = [datasets(r,d) for r in (TRAIN,VALID)]
    del d
    risk = lambda p: (p["ridge"]-p["y"]).square().mean((1,2,3,4)).cpu().numpy()
    base = risk(torch_valid)
    prob, scale = sampling(train,risk(torch_train))
    scale = torch.as_tensor(scale,device="cuda",dtype=torch.float32)
    print("source",len(train),len(valid),len(holdout_ids),torch.cuda.memory_allocated(),flush=True)
    for arm in arms:
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        model = field(arm).cuda()
        view_rng = np.random.default_rng(seed+31972)
        opt = torch.optim.AdamW(model.parameters(),lr=.001)
        scaler = torch.cuda.amp.GradScaler(init_scale=512)
        name = f"{arm}_{seed}_{budget}"
        best = float("inf")
        logs = []
        began = time.perf_counter()
        for step in range(budget+1):
            row = dict(step=step)
            if step % 150 == 0 or step == budget:
                score,mse = validate(model,torch_valid,valid,base,batch)
                row["criterion"] = score
                if step==0:
                    center_field = "history" if arm in ("history",)+ANCHOR_ARMS else "ridge"
                    center = (torch_valid[center_field]-torch_valid["y"]).square().mean((1,2,3,4)).cpu().numpy()
                    assert np.array_equal(mse,center)
                if score < best:
                    best = score
                    path = HERE/f"{name}.pt"
                    torch.save(dict(weights=model.state_dict(),arm=arm,seed=seed,budget=budget,step=step,
                                    criterion=score,amp="float16"),path)
                    valid[KEYS].assign(mse=mse,ridge=base).to_csv(HERE/f"{name}_windows.csv.gz",index=False)
                    selected = dict(step=step,criterion=score,sha=file_hash(path))
                print(name,step,score,round(time.perf_counter()-began,2),flush=True)
            if step<budget:
                model.train()
                ids = rng.choice(len(train),size=batch,replace=True,p=prob)
                removed = view_rng.random(batch)<.25 if arm=="history_anchor_withdrawal" else None
                f,y = features(torch_train,ids,arm,withdrawal=removed)
                with torch.autocast(device_type="cuda",dtype=AMP):
                    prediction, low, diff, memory = model(*f,details=True)
                error = (prediction-y).square()
                objective = (error.mean((1,2,3,4))/scale[ids]).mean()
                opt.zero_grad(set_to_none=True)
                scaler.scale(objective).backward()
                scaler.unscale_(opt)
                hgrad=float(model.history[0].weight.grad.norm())
                sgrad=float(model.memory.proxy[0].weight.grad.norm())
                tgrad=float(model.causal[0].weight.grad.norm())
                if step==1:
                    assert min(hgrad,sgrad,tgrad)>0,(hgrad,sgrad,tgrad)
                grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(),2))
                opt.param_groups[0]["lr"] = .001 if step < 2*budget/3 else .00025
                before = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                assert scaler.get_scale() >= before, (arm,step,"overflow")
                raw=[error.mean(),objective,error[:,:,:1].mean(),error[:,:,:5].mean(),error[:,:,-5:].mean(),
                     (low+diff).square().mean(),low.square().mean(),diff.square().mean(),
                     memory.float().var(unbiased=False)]
                keys=["mse","objective","first","early5","late5","correction_energy","coarse_energy","local_energy","state_variance"]
                row.update(zip(keys,torch.stack(raw).tolist()))
                row.update(grad=grad,hist_grad=hgrad,support_grad=sgrad,temporal_grad=tgrad)
            logs.append(row)
        pd.DataFrame(logs).to_csv(HERE/f"{name}_train.csv",index=False)
        identity=dict(arm=arm,seed=seed,budget=budget,batch=batch,windows=len(train),validation=len(valid),
                      file_count=len(holdout_ids),params=sum(p.numel() for p in model.parameters()),amp="float16",
                      time_s=time.perf_counter()-began,selected=selected,
                      code={p.name:file_hash(p) for p in (Path(__file__),HERE/"differential_model.py",HERE/"differential_data.py",HERE/"field_variants.py")},
                      cache={r:file_hash(HERE/f"{r}_identity.json") for r in roles})
        (HERE/f"{name}_identity.json").write_text(json.dumps(identity,indent=2)+"\n")


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--arms",nargs="+",choices=ALL_ARMS,default=ARMS)
    a.add_argument("--seed",type=int,default=42)
    a.add_argument("--budget",type=int,default=900)
    a.add_argument("--batch",type=int,default=12)
    args=a.parse_args()
    run(args.arms,args.seed,args.budget,args.batch)
