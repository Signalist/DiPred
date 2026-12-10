"""Train and score matched residual readers on admitted near-full source forecasts."""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from boundary_data import NEAR, load_fold, ordered
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from score_innovation_assay import files
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp
from train_coverage import gradient
from train_fresh_state import packet, score


HERE=Path(__file__).resolve().parent
STEPS=(128,384)


def pick(design,key,idx):
    map_,a,s=design
    return map_[key][idx],a[idx],s[idx]


@torch.no_grad()
def forecast(model,fields,mode,key):
    return torch.cat([model(*pick(fields,key,slice(i,i+12)),mode)[0].cpu()
                      for i in range(0,len(fields[1]),12)])


def fit_model(cl,mode,key,training,held,truth,ledger,folder,seed,checkpoints=STEPS):
    torch.manual_seed(seed)
    model=cl().cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.002)
    denominator=float((truth-training[1]).square().mean())
    first=pick(training,key,slice(0,4))
    y,z=model(*first,mode)
    assert torch.equal(y,first[1]) and z.var()>0
    del y,z
    train=[];issues={}
    start=perf_counter()
    for i,indices in enumerate(ledger,1):
        idx=torch.as_tensor(indices,device="cuda")
        q,a,s=pick(training,key,idx)
        optimizer.zero_grad(set_to_none=True)
        p,h=model(q,a,s,mode)
        risk=(p-truth[idx]).square().mean((1,3,4))
        loss=risk.mean()
        (loss/denominator).backward()
        norms=[gradient(v).item() for v in model.children()]
        if i==2:
            assert min(norms)>0,(mode,key,norms)
        assert np.isfinite([loss.item(),*norms]).all()
        train.append([i,loss.item(),risk[:,0].mean().item(),risk[:,:5].mean().item(),risk[:,-5:].mean().item(),
                      (p-a).square().mean().item(),h.var().item(),*norms])
        optimizer.step()
        if i in checkpoints:
            folder.mkdir(exist_ok=True,parents=True)
            torch.save(model.state_dict(),folder/f"step{i}.pt")
            issues[i]=forecast(model,held,mode,key)
    cols=["step","mse","first","early5","late5","energy","state_variance"]+[f"{n}_grad" for n,_ in model.named_children()]
    pd.DataFrame(train,columns=cols).to_csv(folder/"train.csv",index=False)
    save(folder,coleads=20,seconds=perf_counter()-start,seed=seed,trials=len(ledger),params=sum(x.numel() for x in model.parameters()))
    return issues,forecast(model,training,mode,key)


def summary(data,modes):
    raw=data.query('role=="held"')
    augmented=raw.assign(first=raw.mse.where(raw.lead.eq(1)),early5=raw.mse.where(raw.lead.le(5)),
                         late5=raw.mse.where(raw.lead.ge(16)))
    cols=["mse","first","early5","late5","dynamic","mean_field","lag1","lag4"]
    comparison=[]
    for step,frame in augmented.groupby("checkpoint"):
        f=files(frame,["arm"],cols)
        for metric in cols:
            v=f[metric].unstack("arm")
            for arm in modes:
                for ref in ["published_hidden","near_archived_raw",*modes]:
                    if ref!=arm:
                        comparison.append(dict(step=step,metric=metric,arm=arm,reference=ref,
                                               **boot(v[[arm,ref]],gain)))
    return pd.DataFrame(comparison)


def run(cl,modes,features,out,protocol,main,seed):
    setup()
    torch.set_num_threads(4)
    origin=trusted(NEAR,"physical_leads.csv.gz")
    old=pd.read_csv(NEAR/"physical_leads.csv.gz",low_memory=False).query('role=="held"')
    old=old[old.arm.isin(["parallel_raw","native","simple_refit","frozen_strong","ordinary_ridge"])]
    old=old.assign(arm=old.arm.replace("parallel_raw","near_archived_raw"),seed=seed)
    results=[]
    for j in (0,1,2):
        cases,note=load_fold(j)
        a,truth,_=cases["fitting"]
        b,y,_=cases["held"]
        learn,evaluate=(features(cases[k]) for k in ("fitting","held"))
        ledger=ordered(a,truth,j,seed)
        fitting,held=packet(a,truth),packet(b,y)
        fits={k:fit_model(cl,route,key,learn,evaluate,truth.cuda(),ledger,out/str(j)/k,seed)
              for k,(route,key) in modes.items()}
        lines=[]
        for i in STEPS:
            outcomes={k:x[0][i] for k,x in fits.items()}
            lines.append(score(held,{"published_hidden":held.anchor,**outcomes},"held",i,j))
        lines.append(score(fitting,{k:x[1] for k,x in fits.items()},"fitting",STEPS[-1],j))
        records=pd.concat(lines,ignore_index=True).assign(seed=seed)
        folder=out/str(j)
        records.to_csv(folder/"leads.csv.gz",index=False,compression=GZIP)
        pd.DataFrame(ledger).to_csv(folder/"draws.csv",index=False,header=False)
        save(folder,fold=j,held_windows=len(held.obs),source_windows=len(fitting.obs),data_receipt=note["reference_binding"])
        results.append(records)
        print(out.name,"fold",j,len(held.obs),flush=True)
    final=pd.concat([*results,old],ignore_index=True)
    if "global_raw" in modes and seed==42:
        check=final.query('role=="held" and arm=="global_raw"')
        keys=["file","boundary","rate","lead","fold","checkpoint"]
        pair=check.merge(old.query('arm=="near_archived_raw"'),on=keys,validate="one_to_one")
        assert len(pair)==len(check)
        np.testing.assert_allclose(pair.mse_x,pair.mse_y,atol=1e-9,rtol=6e-6)
    final.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    paired=summary(final,modes)
    paired.to_csv(out/"paired.csv",index=False)
    save(out,code=filestamp(main),trainer=filestamp(__file__),protocol=filestamp(protocol),
         origin=filestamp(NEAR/"receipt.json"),source_issues=origin["reference"],seed=seed,
         models=3*len(modes),updates=3*len(modes)*STEPS[-1],new_native_denoises=0,new_confirmation_opened=0)
    print(paired.query('step==384 and (metric=="mse" or metric=="first") and reference in ["published_hidden","near_archived_raw"]')
          [["metric","arm","reference","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)
