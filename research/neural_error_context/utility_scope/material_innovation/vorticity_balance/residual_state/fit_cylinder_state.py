"""Fit parameter-matched low-band residual states and preserve physical velocity scoring."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired, render
from cylinder_data import BASE, BINDINGS, HERE, HISTORY, ID, read
from fit_material import METRICS, set_device
from kinematics_data import digest
from physical_metrics import rows
from sequence_model import ARMS, MAIN, ResidualState, inputs, low, synthesize

OUT = HERE/"results"
SNAPSHOTS=(360,600)
BATCH=8
METRIC=("mse","first","early5","late5","dynamic","mean_field","lag1","lag4")
LABELS=dict(native="Native",simple_refit="SimpleRes",spatial_midpoint="Frozen spatial midpoint",
            spatial_history="Frozen spatial history",native_k1="Single-state Native",native_k4="Four-state Native",
            parallel="Matched parallel",history_query="History query",history_only="Zero-Native state")


def anchor(mode):
    return HISTORY if mode=="history_only" else BASE


def features(bank, index, arm):
    query = "history_endpoint" if arm in ("history_query","history_only") else "native"
    return inputs(bank["x"],bank[anchor(arm)],bank[query],bank["hindcast"],index.rate.to_numpy(),arm)


def schedule(index, seed, steps):
    rng = np.random.default_rng(seed)
    files = {k:g.index.to_numpy() for k,g in index.groupby("file",sort=True)}
    order = []
    for _ in range(steps):
        active = rng.choice(list(files),size=BATCH,replace=False)
        order.append(np.asarray([rng.choice(files[k]) for k in active],dtype=np.int64))
    return order


def normalization(bank, idx):
    loss = (bank[BASE]-bank["y"]).square().mean((1,2,3,4)).cpu().numpy()
    merged = idx.assign(loss=loss)
    scales = merged.groupby(["rate","file"]).loss.mean().groupby("rate").mean()
    values = torch.as_tensor(idx.rate.map(scales).to_numpy(),dtype=torch.float32,device="cuda")
    assert (values>0).all()
    return scales.to_dict(),values


def train_model(bank,index,mode,order,seed,norm,path):
    torch.manual_seed(seed)
    model = ResidualState().cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.0005)
    history,current = features(bank,index,mode)
    base,truth = bank[anchor(mode)],bank["y"]
    trace, checkpts, mini_times = [],{},[]
    start = perf_counter()
    for k,ids in enumerate(order,1):
        opt.zero_grad(set_to_none=True)
        out,z = model(history[ids],current[ids],mode)
        d = synthesize(out)
        value = base[ids]+d
        if k==1:
            assert torch.equal(value,base[ids])
        mse = (truth[ids]-value).square().mean((1,3,4))
        obj = (mse.mean(1)/norm[ids]).mean()
        obj.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
        latent_grad = model.recurrent.weight.grad.norm()
        initial_grad = model.initial.weight.grad.norm()
        input_grad = model.history.weight.grad.norm()
        if k==4:
            assert min(latent_grad.item(),initial_grad.item(),input_grad.item())>0,(mode,k)
        opt.step()
        with torch.no_grad():
            values = torch.stack((obj,mse.mean(),mse[:,0].mean(),mse[:,:5].mean(),mse[:,-5:].mean(),
                                  d.square().mean(),z.var(dim=2).mean(),grad,latent_grad,initial_grad,input_grad)).cpu().tolist()
        assert np.isfinite(values).all(),(mode,k)
        trace.append((k,*values))
        if k in SNAPSHOTS:
            f = path/f"{mode}_{k}.pt"
            torch.save(model.state_dict(),f)
            checkpts[str(k)] = digest(f)
            mini_times.append(dict(step=k,seconds=perf_counter()-start))
            print(mode,k,"physical MSE",round(values[1],9),"seconds",round(mini_times[-1]["seconds"],1),flush=True)
    columns = ("update","loss","mse","first","early5","late5","delta_energy","variance","grad",
               "state_grad","initial_grad","input_grad")
    pd.DataFrame(trace,columns=columns).to_csv(path/f"{mode}_training.csv",index=False)
    return dict(weights=checkpts,params=sum(w.numel() for w in model.parameters()),zero_start=True,
                step4_gradient=dict(zip(columns[-3:],trace[3][-3:])),train_seconds=mini_times[-1]["seconds"])


def restore(arm,step,folder,claim):
    path = folder/f"{arm}_{step}.pt"
    assert digest(path)==claim["heads"][arm]["weights"][str(step)]
    model = ResidualState().cuda().eval()
    model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    return model


@torch.inference_mode()
def predict(model, bank, index, arm):
    a,b = features(bank,index,arm)
    out = [synthesize(model(v,q,arm)[0]) for v,q in zip(a.split(8),b.split(8))]
    return bank[anchor(arm)]+torch.cat(out)


def evaluate(bank,index,heads,folder):
    records = index[list(ID)].to_dict("records")
    score = []
    for at in SNAPSHOTS:
        candidates = {name:bank[name] for name in (*BINDINGS,BASE,HISTORY)}
        candidates.update({arm:predict(restore(arm,at,folder,heads),bank,index,arm) for arm in ARMS})
        for arm,p in candidates.items():
            raw = rows(records,arm,p,bank["y"],bank[anchor(arm)])
            score.extend(dict(row,checkpoint=at) for row in raw)
    return pd.DataFrame(score)



def verify_clock(index, bank):
    # The pinned archive retains physical origin/clock identities and exact target fields.
    keys = ["file","boundary","member"]
    fast = index[index.rate.eq(1)].sort_values(keys)
    slow = index[index.rate.eq(2)].sort_values(keys)
    assert np.array_equal(fast[keys].to_numpy(),slow[keys].to_numpy())
    assert np.allclose(2*fast["dt"].to_numpy(),slow["dt"].to_numpy(),rtol=0,atol=2e-7)
    assert np.array_equal((index.origin.to_numpy()+19)*index.rate.to_numpy(),index.boundary.to_numpy())
    a,b = fast.index.to_numpy(),slow.index.to_numpy()
    assert torch.equal(bank["x"][a,:,1::2],bank["x"][b,:,-10:])
    assert torch.equal(bank["y"][a,:,1::2],bank["y"][b,:,:10])


def finished_training(folder):
    # Recover complete, already-trained arms after a failure in offline scoring only.
    n = sum(w.numel() for w in ResidualState().parameters())
    claims = {}
    for arm in ARMS:
        trace = pd.read_csv(folder/f"{arm}_training.csv")
        assert trace["update"].tolist()==list(range(1,SNAPSHOTS[-1]+1))
        grads = trace.loc[3,["state_grad","initial_grad","input_grad"]].to_dict()
        assert min(grads.values())>0 and np.isfinite(trace.to_numpy()).all()
        state = {str(step):digest(folder/f"{arm}_{step}.pt") for step in SNAPSHOTS}
        claims[arm] = dict(weights=state,params=n,zero_start=trace.delta_energy.iloc[0]==0,
                           step4_gradient=grads,reused_checkpoint=True)
        assert bool(claims[arm]["zero_start"])
        claims[arm]["zero_start"] = True
    return claims


def report(raw, path):
    identity = [*ID,"arm","checkpoint"]
    assert not raw.duplicated([*identity,"lead"]).any()
    assert raw.groupby(identity).lead.nunique().eq(20).all()
    raw.to_csv(path/"physical_leads.csv.gz",index=False)
    score = raw.assign(first=raw.mse.where(raw.lead.eq(1)),early5=raw.mse.where(raw.lead.le(5)),
                       late5=raw.mse.where(raw.lead.ge(16)))
    key = ["panel","rate","role","domain","file","checkpoint","arm"]
    files = score.groupby(key)[list(METRICS)].mean().reset_index()
    files.to_csv(path/"physical_files.csv",index=False)
    clock = score[((score.rate==1)&score.lead.mod(2).eq(0))|((score.rate==2)&score.lead.le(10))].copy()
    clock["common_lead"] = np.where(clock.rate.eq(1),clock.lead//2,clock.lead)
    clock.to_csv(path/"exact_clock.csv.gz",index=False)
    paired_rows = []
    for name,data,metrics in (("whole",files,METRIC),("common",clock,("mse",))):
        for (panel,rate,step),f in data.groupby(["panel","rate","checkpoint"]):
            for arm in (MAIN,"native_k1","parallel","history_query","history_only"):
                for r in sorted(set(f.arm)-{arm}):
                    subset = f[f.arm.isin((arm,r))]
                    for m in metrics:
                        p = paired(subset,m,"arm",arm,r)
                        a = subset.groupby(["file","arm"])[m].mean().groupby(level="arm").mean()
                        paired_rows.append(dict(panel=panel,rate=rate,checkpoint=step,view=name,
                                                arm=arm,reference=r,metric=m,absolute=a[arm],ref_absolute=a[r],**p))
    pd.DataFrame(paired_rows).to_csv(path/"paired.csv",index=False)
    curves = score.groupby([*key,"lead"]).mse.mean().groupby(level=["panel","rate","checkpoint","arm","lead"]).mean().reset_index()
    curves.to_csv(path/"curves.csv",index=False)
    for (panel,rate),z in curves[curves.checkpoint.eq(SNAPSHOTS[-1])].groupby(["panel","rate"]):
        curve = z.pivot(index="lead",columns="arm",values="mse")
        assert list(curve.index)==list(range(1,21))
        render(curve,LABELS,path/f"{panel}_rate{rate}")
    return len(clock)


def main(seed, score_only=False):
    set_device()
    folder = OUT/str(seed)
    folder.mkdir(exist_ok=True,parents=True)
    panels = iter(read())
    panel,train,index = next(panels)
    assert panel=="fit" and (len(index),index.file.nunique())==(224,28)
    order = schedule(index,seed,SNAPSHOTS[-1])
    norm,scale = normalization(train,index)
    small = {k:v[:2] for k,v in train.items()}
    for arm in ARMS:
        a = features(small,index.iloc[:2],arm)
        substitute = dict(small,y=torch.full_like(small["y"],float("nan")))
        b = features(substitute,index.iloc[:2],arm)
        assert all(torch.equal(x,y) for x,y in zip(a,b))
    # The held-label substitution above uses a separate tensor.
    all_heads = (finished_training(folder) if score_only else
                 {arm:train_model(train,index,arm,order,seed,scale,folder) for arm in ARMS})
    assert len({a["params"] for a in all_heads.values()})==1
    receipt = dict(code=digest(Path(__file__)),model=digest(HERE/"sequence_model.py"),
                   archive=digest(HERE/"data_receipt.json"),seed=seed,fit_windows=len(index),
                   fit_files=index.file.nunique(),batches_sha=hashlib.sha256(np.stack(order).tobytes()).hexdigest(),
                   batch_size=BATCH,scale=norm,snapshots=list(SNAPSHOTS),heads=all_heads,
                   native_calls_fit_or_eval=0,independent_confirmation_opened=0)
    held = []
    for role,test,idx in panels:
        assert set(index.file).isdisjoint(set(idx.file))
        verify_clock(idx,test)
        held.append(evaluate(test,idx,receipt,folder))
        print(role,len(idx),"scored",flush=True)
    raw = pd.concat(held,ignore_index=True)
    receipt.update(physical_leads=len(raw),clock_leads=report(raw,folder))
    (folder/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(len(raw),"genuine physical lead records",flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--score-only",action="store_true")
    a=p.parse_args()
    main(a.seed,a.score_only)
