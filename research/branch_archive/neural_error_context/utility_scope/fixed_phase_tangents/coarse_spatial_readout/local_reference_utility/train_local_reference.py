"""Train local mixers and direct residual mechanisms on separate numerical and measured sources."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from differential_data import Support
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from innovation_assay import long_rows, measures
from score_innovation_assay import files, shared_clock
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp
import train_coverage as old

from local_corrector import LocalCorrector, MODES, assemble, observed_features, pool, projection
from reference_data import current, ids_allowed, measured, numerical_anchors, slices, unchecked_numeric


HERE=Path(__file__).resolve().parent
OUT=HERE/"results"
NUMERIC_ACCESS=HERE.parent/"native_reference_access"/"results"
TRAIN_GROUPS=("old_numeric","current_numeric","measured_original","measured_expanded")
SEED=42
STEPS=(128,384)


def features(p,helper):
    obs,anchor,history,native=(q.cuda() for q in (p.obs,p.anchor,p.history,p.native))
    rate=torch.as_tensor(p.meta.rate.to_numpy(),device=obs.device)
    return assemble(obs,native,history,anchor,rate,observed_features(obs,rate,helper))


@torch.no_grad()
def test_audit(head,p):
    z={k:v[:2] for k,v in p.items()}
    result=head(**z)
    start=z["anchor"] if head.mode in ("parallel_direct","projected_residual") else .5*(z["anchor"]+z["history"])
    torch.testing.assert_close(result,start,rtol=0,atol=3e-7)
    d=(z["anchor"]-z["history"])/z["scale"]
    v=z["backtest"][:,:2].mean((3,4),keepdim=True).expand_as(d).contiguous()
    u=projection(v,d)
    inner=pool((u*d).sum(1,keepdim=True)).abs()
    size=pool(d.square().sum(1,keepdim=True))
    assert float(inner[size>1e-8].max())<2e-6 if (size>1e-8).any() else True


def issue(head,pack,indices):
    return head(**{k:v[indices] for k,v in pack.items()})


@torch.no_grad()
def snapshot(head,pack,truth):
    return torch.cat([issue(head,pack,slice(start,start+12)).cpu() for start in range(0,len(truth),12)])


def physical(point,y):
    r=(point-y).square().mean((1,3,4))
    return r,torch.stack((r.mean(),r[:,0].mean(),r[:,:5].mean(),r[:,-5:].mean()))


def fit(mode,train,truth,draws,scale,folder,steps):
    torch.manual_seed(SEED)
    net=LocalCorrector(mode).cuda()
    test_audit(net,train)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.002)
    logs=[]; fixed=[]
    begin=perf_counter()
    for step,j in enumerate(draws,1):
        ix=torch.as_tensor(j,device="cuda")
        opt.zero_grad(set_to_none=True)
        predicted=issue(net,train,ix)
        q,losses=physical(predicted,truth[ix])
        (q.mean()/scale).backward()
        norms=torch.stack((old.gradient(net),old.gradient(net.encode),old.gradient(net.output)))
        if step==2:
            assert (norms>0).all()
        energy=(predicted-train["anchor"][ix]).square().mean()
        assert torch.isfinite(norms).all()
        logs.append([step,*losses.detach().cpu().tolist(),float(energy.detach()),*norms.detach().cpu().tolist()])
        opt.step()
        if step in steps:
            with torch.no_grad():
                version=snapshot(net,train,truth)
                _,train_loss=physical(version,truth.cpu())
                fixed.append([step,*train_loss.tolist()])
            if folder is not None:
                folder.mkdir(exist_ok=True,parents=True)
                torch.save(net.state_dict(),folder/f"step{step}.pt")
    if folder is not None:
        columns=["update","mse","first","early5","late5"]
        pd.DataFrame(logs,columns=columns+["energy","gradient","encoder_grad","decoder_grad"]).to_csv(folder/"train.csv",index=False)
        pd.DataFrame(fixed,columns=columns).to_csv(folder/"fixed_train.csv",index=False)
        save(folder,mode=mode,seed=SEED,updates=len(draws),seconds=perf_counter()-begin,
             physical_scale=scale,train_windows=len(truth),parameters=sum(p.numel() for p in net.parameters()),
             new_native_denoises=0,new_confirmation_opened=0)


def empirical(source,train):
    """Empirical constant for each physical cadence and forecast lead fitted only on the source."""
    h=train["history"]
    d=train["anchor"]-h
    e=source.target.cuda()-h
    rates=source.meta.rate.to_numpy()
    complete={}
    for rate in sorted(set(rates)):
        select=np.flatnonzero(rates==rate)
        rows=source.meta.iloc[select]
        weight=rows.file.map(1/rows.file.value_counts()).to_numpy()
        w=torch.as_tensor(weight,device=d.device,dtype=d.dtype)[:,None,None,None,None]
        numer=((e*d)[select]*w).sum((0,1,3,4))
        denom=(d.square()[select]*w).sum((0,1,3,4))
        global_=(numer.sum()/denom.sum().clamp_min(1e-8)).clamp(0,1)
        complete[int(rate)]=(global_.cpu(),(numer/denom.clamp_min(1e-8)).clamp(0,1).cpu())
    return complete


@torch.no_grad()
def baselines(packet,coef):
    h,a=packet.history,packet.anchor
    d=a-h
    rate=packet.meta.rate.to_numpy()
    constant=torch.tensor([coef[k][0] for k in rate])[:,None,None,None,None]
    clock=torch.stack([coef[k][1] for k in rate])[:,None,:,None,None]
    return dict(history_anchor=h,native_anchor=a,equal_pair=h+.5*d,source_constant=h+constant*d,
                source_lead=h+clock*d,**packet.references)


def read_train(folder,mode,step):
    net=LocalCorrector(mode).cuda().eval()
    w=folder/mode
    trusted(w,f"step{step}.pt")
    net.load_state_dict(torch.load(w/f"step{step}.pt",map_location="cpu",weights_only=True))
    return net


def summary(raw):
    rows=[]
    z=raw.assign(first=raw.mse.where(raw.lead.eq(1)),early5=raw.mse.where(raw.lead.le(5)),
                 late5=raw.mse.where(raw.lead.ge(16)))
    for (scope,step),q in z.groupby(["scope","checkpoint"]):
        splits=[("full",q),*((f"rate{k}",a) for k,a in q.groupby("rate")),
                *((f"matched{k}",a) for k,a in shared_clock(q).groupby("rate"))]
        for clock,chunk in splits:
            metrics=("mse",) if clock.startswith("matched") else ("mse","first","early5","late5","dynamic","mean_field","lag1","lag4")
            f=files(chunk,["arm"],metrics)
            for metric in metrics:
                point=f[metric].unstack("arm")
                comparisons=[("local_signed","local_raw"),("projected_residual","parallel_direct"),
                             ("projected_residual","local_signed")]
                for arm in MODES:
                    comparisons.extend((arm,k) for k in ("native_anchor","history_anchor","source_constant",
                                       "source_lead","ordinary_ridge","ordinary_logit","full_ensemble","known_mixed",
                                       "known_inherited","known_history","older_strong"))
                for a,b in comparisons:
                    if b in point:
                        rows.append(dict(scope=scope,checkpoint=step,clock=clock,metric=metric,arm=a,reference=b,
                                         **boot(point[[a,b]],gain)))
    return pd.DataFrame(rows)


def prior_scores(scope,step,rows):
    if scope=="current_numeric":
        source=NUMERIC_ACCESS
        name={"mixed_w16":"known_mixed","inherited_native":"known_inherited","strict_history":"known_history"}
    elif scope=="old_numeric":
        source=NUMERIC_ACCESS/"old_transfer"
        name={"mixed_direct":"known_mixed","inherited_native":"known_inherited","strict_history":"known_history",
              "empty_recurrent":"older_strong"}
    else:
        return None
    trusted(source,"leads.csv.gz")
    prior=pd.read_csv(source/"leads.csv.gz")
    q=prior[prior.arm.isin(name)&prior.seed.eq(42)&prior.checkpoint.eq(step)].copy()
    cols=["file","group","origin","rate","boundary"]
    result=q.merge(rows[cols],on=cols,validate="many_to_one").assign(scope=scope)
    result["arm"]=result.arm.map(name)
    assert len(result)==len(rows)*len(name)*20
    return result


def run():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke",action="store_true")
    args=ap.parse_args()
    setup()
    torch.set_num_threads(4)
    helper=Support()
    measured_=measured()
    source={"numeric":unchecked_numeric("fit"),"measured":measured_["source_new"]}
    held=dict(old_numeric=numerical_anchors(unchecked_numeric("source_held"),False),
              current_numeric=current(helper),measured_original=measured_["measured_original"],
              measured_expanded=measured_["measured_expanded"])
    finished={}
    consumed=[]
    records=[]
    for scope in TRAIN_GROUPS:
        p=held[scope]
        domain="numeric" if "numeric" in scope else "measured"
        fit_source=source[domain]
        nt=features(p,helper)
        for group,part in p.meta.groupby("group"):
            ids=part.index.to_numpy()
            evaluation=slices(p,ids)
            ix,removed=ids_allowed(fit_source,evaluation)
            if len(ix)==0:
                raise ValueError(f"No admitted training after real group/content checks for {scope}, {group}")
            token=hashlib.sha256(ix.tobytes()).hexdigest()[:12]
            key=(domain,token)
            sf=OUT/"fits"/domain/token
            steps=(6,) if args.smoke else STEPS
            if key not in finished:
                chunk=slices(fit_source,ix)
                if domain=="numeric":
                    chunk=numerical_anchors(chunk,True)
                query=features(chunk,helper)
                target=chunk.target.cuda()
                dtype_scale=float(physical(query["anchor"],target)[0].mean())
                draws=old.draws(chunk.meta,SEED,steps[-1])
                assert dtype_scale>0
                for name in MODES:
                    fit(name,query,target,draws,dtype_scale,None if args.smoke else sf/name,steps)
                if args.smoke:
                    print(scope,group,"all true gradient checks complete",flush=True)
                    return
                roster=chunk.meta[["file","group","origin","rate","boundary"]].assign(source_row=ix)
                roster.to_csv(sf/"training_rows.csv",index=False)
                pd.DataFrame(draws).to_csv(sf/"draws.csv",index=False,header=False)
                save(sf,source=chunk.identity,data_code=filestamp(HERE/"reference_data.py"),
                     experiment=filestamp(HERE/"local_corrector.py"),train_windows=len(ix),updates=len(MODES)*steps[-1],
                     new_native_denoises=0,new_confirmation_opened=0)
                finished[key]=empirical(chunk,query)
            issued=baselines(evaluation,finished[key])
            domain_scores=[]
            for step in steps:
                x={k:v[ids] for k,v in nt.items()}
                all_={**issued,**{name:snapshot(read_train(sf,name,step),x,evaluation.target) for name in MODES}}
                a,y=evaluation.anchor,evaluation.target
                m=torch.ones_like(y[:,:1])
                for arm,f in all_.items():
                    value=measures(y,f,m,a,f-a)
                    domain_scores.append(long_rows(evaluation.meta,SEED,scope,arm,value).assign(checkpoint=step))
                old_scores=prior_scores(scope,step,evaluation.meta)
                if old_scores is not None:
                    domain_scores.append(old_scores)
            raw=pd.concat(domain_scores,ignore_index=True)
            col=["scope","file","group","rate","origin","boundary","checkpoint","lead","arm"]
            assert not raw.duplicated(col).any()
            folder=OUT/"held"/scope/str(int(group))
            folder.mkdir(exist_ok=True,parents=True)
            raw.to_csv(folder/"leads.csv.gz",compression=GZIP,index=False)
            save(folder,held_groups=[int(group)],held=evaluation.identity,removals=removed,
                 fit=filestamp(sf/"receipt.json"),held_windows=len(ids),train_windows=len(ix),
                 new_native_denoises=0,new_confirmation_opened=0)
            records.append(raw)
            consumed.append(dict(scope=scope,group=int(group),rows=len(ids),fit_id=token,source_domain=domain))
            print(scope,int(group),"done",len(ix),flush=True)
    z=pd.concat(records,ignore_index=True)
    z.to_csv(OUT/"leads.csv.gz",compression=GZIP,index=False)
    pairs=summary(z)
    pairs.to_csv(OUT/"paired.csv",index=False)
    pd.DataFrame(consumed).to_csv(OUT/"fits_and_holds.csv",index=False)
    save(OUT,seed=SEED,folds=len(records),distinct_fits=len(finished),updates=len(finished)*len(MODES)*STEPS[-1],
         code=filestamp(__file__),data=filestamp(HERE/"reference_data.py"),model=filestamp(HERE/"local_corrector.py"),
         protocol=filestamp(HERE/"PROTOCOL.md"),new_native_denoises=0,new_confirmation_opened=0)
    print(pairs.query('checkpoint==384 and clock=="full" and metric=="mse"').round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
