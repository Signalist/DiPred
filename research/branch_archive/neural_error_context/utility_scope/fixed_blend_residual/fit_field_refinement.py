"""Train paired vector refinement hypotheses on accepted held-group calibration."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from fit_dynamic import setup
from fit_phase import GZIP,output_rows,save,trusted
from piv_bridge import SPLITS
from score_blend import read

from calibration_data import held_archive,held_fold,source_fold
from refinement_net import ARMS,RefineHead
from stage_refinement_fields import HERE,OUT as SOURCE,PREVIOUS,SEEDS,filestamp

OUT=HERE/"fits"
STEPS=(48,144,432)
BASE="fixed_half"


def draw(rows,seed):
    rng=np.random.default_rng(seed)
    registry={g:{f:{int(q):r.index.to_numpy() for q,r in z.groupby("rate")}
                 for f,z in p.groupby("file")}
              for g,p in rows.groupby("group")}
    draw=[]
    for _ in range(STEPS[-1]):
        squad=[]
        remaining={g:dict(f) for g,f in registry.items()}
        for channel in (1,2)*min(4,len(rows.file.unique())//2):
            group=int(rng.choice(list(remaining)))
            selected=rng.choice(list(remaining[group]))
            values=remaining[group].pop(selected)
            assert set(values)=={1,2}
            if not remaining[group]:
                del remaining[group]
            squad.append(int(rng.choice(values[channel])))
        draw.append(squad)
    nums=np.array(draw)
    assert nums.ndim==2 and rows.file.iloc[nums.ravel()].to_numpy().reshape(nums.shape).shape==nums.shape
    assert all(len(set(batch))==len(batch) for batch in rows.file.iloc[nums.ravel()].to_numpy().reshape(nums.shape))
    return nums


def train(p,y,schedule,w,base,arm,seed,definition):
    if (base/"receipt.json").is_file():
        mark=trusted(base,"train.csv")
        assert mark["definition"]==definition and mark["updates"]==len(schedule)
        return
    base.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(seed)
    model=RefineHead().cuda()
    count=sum(v.numel() for v in model.parameters())
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0008,weight_decay=.001)
    result=[]
    start=perf_counter()
    for t,m in enumerate(schedule,1):
        i=torch.as_tensor(m,device=y.device)
        pr,d,z=model(p,i,arm)
        residual=y[i]-p.mean[i]
        error=(pr-y[i]).square().mean((1,3,4))
        loss=error.mean()/w
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient=torch.nn.utils.clip_grad_norm_(model.parameters(),.8)
        a,b,c=(v.weight.grad.norm() for v in (model.out,model.observed[0],model.query))
        if t==1:
            assert torch.equal(pr,p.mean[i]) and a>0
        if t==2:
            assert min(b,c)>0
        optimizer.step()
        risk=error.mean()
        ep=d.square().mean()
        fit=(residual*d).mean()
        oriented=(d*p.difference[i]).mean((1,3,4)).abs().max()
        values=(loss,risk,error[:,0].mean(),error[:,-5:].mean(),ep,fit,z.var(unbiased=False),
                gradient,a,b,c,oriented)
        result.append([t,perf_counter()-start,*torch.stack(values).detach().cpu().tolist()])
        if t in STEPS:
            torch.save(model.state_dict(),base/f"step{t}.pt")
    keys=("step","seconds","objective","mse","first","last5","increment_energy","alignment",
          "state_variance","gradient","output_gradient","observed_gradient","query_gradient","max_difference_inner_product")
    log=pd.DataFrame(result,columns=keys)
    assert np.isfinite(log.to_numpy()).all()
    log.to_csv(base/"train.csv",index=False)
    save(base,arm=arm,seed=seed,definition=definition,parameters=count,updates=len(schedule),
         new_native_denoises=0,new_confirmation_opened=0)


@torch.inference_mode()
def predict(p,arm,path):
    trusted(path.parent,path.name)
    model=RefineHead().cuda().eval()
    model.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
    ids=torch.arange(len(p.mean),device=p.mean.device)
    return tuple(torch.cat(a) for a in zip(*(model(p,i,arm) for i in ids.split(16))))


def evaluate(out,scope,rows,p,y,known,arms,seed):
    records,actions=[],[]
    mean=p.mean.cpu()
    y=y.cpu()
    for step in STEPS:
        output_rows(records,rows,BASE,step,seed,mean,y,mean)
        for name,guess in known.items():
            output_rows(records,rows,name,step,seed,guess.cpu(),y,mean)
        for arm in arms:
            forecast,delta,_=predict(p,arm,out/arm/f"step{step}.pt")
            dc=delta.cpu()
            dd=p.difference.cpu()
            output_rows(records,rows,arm,step,seed,forecast.cpu(),y,mean)
            v=y-mean
            rem=v-v.mean(2,keepdim=True)
            d0=dc-dc.mean(2,keepdim=True)
            dims=(1,2,3,4)
            values=dict(delta_energy=dc.square().mean(dims),twice_alignment=2*(dc*v).mean(dims),
                        dynamic_delta_energy=d0.square().mean(dims),dynamic_twice_alignment=2*(d0*rem).mean(dims),
                        max_difference_inner_product=(dc*dd).mean((1,3,4)).abs().amax(1))
            actions.append(rows[["panel","file","origin","rate","input_sha256"]].assign(arm=arm,checkpoint=step,seed=seed,
                         **{k:t.numpy() for k,t in values.items()}))
    p_=out/scope
    p_.mkdir(exist_ok=True)
    frame=pd.DataFrame(records)
    keys=["input_sha256","checkpoint","arm"]
    assert not frame.duplicated([*keys,"lead"]).any() and frame.groupby(keys).lead.nunique().eq(20).all()
    prior=read(PREVIOUS/"specialist_envelope","physical_leads.csv.gz")
    a=frame[(frame.arm==BASE)&frame.checkpoint.eq(144)]
    q=prior[prior.scope.eq(scope)&prior.seed.eq(seed)&prior.arm.eq(BASE)&prior.input_sha256.isin(a.input_sha256)]
    match=a.merge(q,on=["input_sha256","lead"],validate="one_to_one",suffixes=("","_old"))
    assert len(match)==len(a)==len(q)
    np.testing.assert_allclose(match.mse,match.mse_old,rtol=6e-6,atol=2e-9)
    frame.to_csv(p_/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.concat(actions,ignore_index=True).to_csv(p_/"actions.csv.gz",index=False,compression=GZIP)
    save(p_,scope=scope,seed=seed,windows=len(rows),new_native_denoises=0,new_confirmation_opened=0)
    print(seed,out.name,scope,"scored",len(rows),flush=True)


def run(fold,seed,arms,cached):
    rows,p,y,subset_ids=source_fold(fold,seed)
    base=OUT/str(seed)/str(fold)
    base.mkdir(exist_ok=True,parents=True)
    schedule=draw(rows,seed+fold*97)
    squared=(y-p.mean).square().mean((1,2,3,4)).cpu().numpy()
    norm=float(rows[["file"]].assign(risk=squared).groupby("file").risk.mean().mean())
    assert np.isfinite(norm) and norm>0
    config=base/"definition.json"
    shipped=rows.copy()
    shipped["bank_index"]=subset_ids
    shipped.to_csv(base/"train_windows.csv",index=False)
    pd.DataFrame(schedule).to_csv(base/"step_draws.csv.gz",index=False,compression=GZIP)
    write(config,dict(code=filestamp(Path(__file__)),model=filestamp(HERE/"refinement_net.py"),seed=seed,fold=fold,
                      calibration=filestamp(SOURCE/"target_disjoint.json"),
                      issued_points=filestamp(SOURCE/"predictions.json"),protocol=filestamp(HERE/"PROTOCOL.md"),
                      rows=filestamp(base/"train_windows.csv"),schedule=filestamp(base/"step_draws.csv.gz"),
                      excluded_reynolds=list(SPLITS[fold]),scale=norm,arms=list(arms),source_windows=len(rows)))
    key=filestamp(config)
    for arm in arms:
        train(p,y,schedule,norm,base/arm,arm,seed,key)
        print(seed,fold,arm,"trained",flush=True)
    scope,meta,data_,truth,refs=held_fold(fold,seed,cached)
    evaluate(base,scope,meta,data_,truth,refs,arms,seed)
    save(base,scope=scope,definition=key,windows_fit=len(rows),updates=len(schedule)*len(arms),
         new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--folds",type=int,nargs="+",default=list(range(4)),choices=range(4))
    a.add_argument("--seed",type=int,choices=SEEDS,default=42)
    a.add_argument("--arms",choices=ARMS,nargs="+",default=list(ARMS))
    opts=a.parse_args()
    setup()
    cache=held_archive()
    for j in opts.folds:
        run(j,opts.seed,tuple(dict.fromkeys(opts.arms)),cache)
