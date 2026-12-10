"""Train and score rank-one neural additions to frozen neural and X-only issues."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from analyze_alignment import paired, render
from episode_data import Support
from fit_modal import schedule
from flow import configure
from frozen_inputs import ANCHORS, ARMS, DATA_FIELDS, HISTORY, HISTORY_ARM, dependencies, directions, features
from frozen_inputs import load_activity, load_registered, projection_stats
from history_basis import XOnlyCenter
from kinematics_data import device, digest
from oracle_panel import unpatch
from physical_metrics import rows
from projected_phase import short_issues, slices, weighting
from readout_data import FIT, VALID
from score_calibrator import METRICS
from score_directions import IDS
from state_data import CHECKPOINT, Native


HERE=Path(__file__).resolve().parent
OUT=HERE/"fit"
LOCAL=Path(os.getenv("DIPRED_FROZEN_TANGENT_CACHE","/tmp/dipred-frozen-tangent-v1"))
SPECS=(*((v,arm) for v in ANCHORS for arm in ARMS),(HISTORY,HISTORY_ARM))
LABELS=dict(native="Native DiPred",simple_refit="SimpleRes refit",prior_final="Frozen prior neural",
            strong_state_history="Strong history",ordinary_logit="Ordinary combination",
            conditioned="Observed-error tangent",deterministic="Deterministic",shifted="Wrong-time tangent",
            normal="Normal tangent",history_only_refit="X-only refit")
META_FIELDS=["role","domain","file","rate","stratum","arm"]


class LocalCoefficient(nn.Module):
    def __init__(self,inputs,width=24):
        super().__init__()
        self.enc=nn.Conv3d(inputs,width,1)
        self.norm=nn.GroupNorm(6,width)
        self.mix=nn.Conv3d(width,width,3,padding=1)
        self.output=nn.Conv3d(width,1,1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self,feature):
        personal=nn.functional.silu(self.norm(self.enc(feature.movedim(-1,1))))
        local=personal+nn.functional.silu(self.mix(personal))
        return 2.5*self.output(local).squeeze(1).tanh()


def metadata(table,registered,keep_directions):
    d=table[IDS].to_csv(index=False).encode()
    return dict(user_inputs=hashlib.sha256(d).hexdigest(),original_references=registered,
                native_weights=digest(CHECKPOINT),cache_module=digest(Path(__file__)),sources=dependencies(),
                low_dimensional_direction_only=True,n=len(table),keep_directions=keep_directions)


@torch.no_grad()
def prepare(data,index,source,keep_dir,helper,native):
    lineage=metadata(index,source,keep_dir)
    key=hashlib.sha256(json.dumps(lineage,sort_keys=True).encode()).hexdigest()[:19]
    p=LOCAL/f"pieces-{key}.pt"
    if p.is_file():
        rec=torch.load(p,map_location="cpu")
        assert rec["lineage"]==lineage
        return {k:{a:v.cuda() for a,v in entry.items()} for k,entry in rec["pieces"].items()},rec["receipt"]
    output={}
    precision=0.
    count=0
    for s in slices(len(index),batch=12):
        x,h,c,b,emp,ff,y=(data[k][s] for k in ("x",HISTORY,"ordinary_logit","native","empirical","fforma6","y"))
        error=short_issues(x,helper)
        native_point,v,w=directions(native,x,error)
        precision=max(precision,float((native_point-b).abs().max()))
        count+=len(x)*2*4
        refs={k:data[k][s] for k in ANCHORS}
        local=features(x,h,c,b,emp,ff,refs,error,v,w)
        for (name,arm),(f,d) in local.items():
            actual=refs.get(name,h)
            stat=projection_stats(y,actual,d)
            assert f.isfinite().all() and stat.isfinite().all()
            values={"f":f,"stat":stat}
            if keep_dir:
                values["dir"]=d.cpu()
            for k,part in values.items():
                output.setdefault((name,arm),{}).setdefault(k,[]).append(part.cpu())
    assert precision<.0015,(precision,index.iloc[0].role)
    assert count==len(index)*8
    pieces={k:{a:torch.cat(v) for a,v in entry.items()} for k,entry in output.items()}
    LOCAL.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(f".{os.getpid()}.tmp")
    receipt=dict(path=p.name,groups=len(pieces),maximum_native_drift=precision,
                 offline_preparation_for_two_tangent_variants=count,native_per_online_case=4,
                 identical_anchor_within_matched_fits=True)
    torch.save(dict(pieces=pieces,lineage=lineage,receipt=receipt),tmp)
    tmp.replace(p)
    print("Cached",len(index),"real windows; native drift",precision,flush=True)
    return {k:{a:v.cuda() for a,v in entry.items()} for k,entry in pieces.items()},receipt


def scales(data,index,anchor):
    a=(data["y"]-data[anchor]).square().mean((1,2,3,4)).cpu().numpy()
    return index.assign(variance=a).groupby(["domain","file"]).variance.mean().groupby(level=0).mean().clip(lower=2e-8).to_dict()


def mean_coefficient(k,pools,indices,s):
    total=np.zeros(2,dtype=np.float64)
    for p,t,mass in zip(pools,indices,(.6,.4)):
        f=p[k]["stat"].mean((2,3,4)).detach().cpu().numpy()
        w=weighting(t,s,mass)
        total+=(f*w[:,None]).sum(0)
    return float(np.clip(total[0]/max(total[1],1e-15),-2.5,2.5))


def train(k,pools,indices,s,draws,seed,output):
    torch.manual_seed(seed)
    first,second=(p[k] for p in pools)
    net=LocalCoefficient(first["f"].shape[-1]).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.0005)
    unit=[torch.tensor([s[d] for d in t.domain],device="cuda",dtype=torch.float32) for t in indices]
    trace=[]
    constant=mean_coefficient(k,pools,indices,s)
    for t,(i,j) in enumerate(draws):
        f=torch.cat((first["f"][i],second["f"][j]))
        dot,norm=torch.cat((first["stat"][i],second["stat"][j])).unbind(1)
        divisor=torch.cat((unit[0][i],unit[1][j]))
        a=net(f)
        if t==0:
            assert not torch.count_nonzero(a).item()
        relative=(a.square()*norm-2*a*dot).mean((1,2,3))
        loss=(relative/divisor).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
        opt.step()
        trace.append(dict(update=t+1,relative_loss=float(loss.detach()),physical_risk_delta=float(relative.detach().mean()),
                          gradient=float(grad),feature_grad=float(net.enc.weight.grad.norm()),
                          coefficient_energy=float(a.detach().square().mean()),
                          prediction_energy=float((a.detach().square()*norm).mean()),
                          alignment=float((a.detach()*dot).mean())))
    traces=pd.DataFrame(trace)
    assert np.isfinite(traces.to_numpy()).all()
    assert traces.coefficient_energy.iloc[0]==0 and traces.feature_grad.iloc[1:6].max()>0
    sname="__".join(k)
    traces.to_csv(output/f"{sname}_training.csv",index=False)
    p=output/f"{sname}.pt"
    torch.save(net.state_dict(),p)
    desc=dict(weights=digest(p),updates=len(draws),seed=seed,features=net.enc.in_channels,
              trainable=sum(w.numel() for w in net.parameters()),invariant_anchor=k[0],train_constant=constant)
    print(k,desc["trainable"],"coefficients trained",round(trace[-1]["relative_loss"],8),flush=True)
    return net.eval(),desc


def physical(g,d):
    return unpatch(g.unsqueeze(-1)*d,5)


def geometry(stat,coef):
    dot,energy=stat.unbind(1)
    cfg=coef.square()*energy-2*dot*coef
    cell=(dot/energy.clamp_min(1e-14)).clamp(-2.5,2.5)
    learned=(2*dot*coef-coef.square()*energy)
    per_window_sign=(dot.mean((1,2,3))/energy.mean((1,2,3)).clamp_min(1e-14)).clamp(-2.5,2.5)
    per_window=per_window_sign[:,None,None,None]
    local_best=2*dot*cell-cell.square()*energy
    line_best=(2*dot*per_window-per_window.square()*energy)
    remap=(-(dot*coef).mean((1,2,3))/((coef.square()*energy).mean((1,2,3))).clamp_min(1e-14))
    gain_factor=-remap.clamp(max=0)
    bounded=2*(dot*coef).mean((1,2,3))*gain_factor-((coef.square()*energy).mean((1,2,3)))*gain_factor.square()
    score=torch.stack((cfg.mean((1,2,3)),learned.mean((1,2,3)),local_best.mean((1,2,3)),line_best.mean((1,2,3)),
                        bounded,(energy>0).float().mean((1,2,3)),coef.abs().mean((1,2,3)),
                        dot.mean((1,2,3)),energy.mean((1,2,3))),dim=1)
    return score


def summarize(data,path):
    f=data.groupby(META_FIELDS)[["mse","dynamic","mean_field","lag1","lag4","fluctuation","fluct_corr"]].mean()
    for k,m in (("first",data.lead.eq(1)),("early5",data.lead.le(5)),("late5",data.lead.ge(16))):
        f[k]=data[m].groupby(META_FIELDS).mse.mean()
    f.reset_index().to_csv(path/"files.csv.gz",index=False)
    f=f.reset_index()
    f.groupby(["domain","stratum","arm","file"])[[*METRICS,"fluctuation","fluct_corr"]].mean().groupby(
        level=["domain","stratum","arm"]).mean().to_csv(path/"absolute.csv")
    scores=[]
    for (domain,stratum),a in f.groupby(["domain","stratum"]):
        for k in (*ARMS,HISTORY_ARM,"conditioned_constant"):
            for ref in sorted(set(a.arm)-{k}):
                for metric in METRICS:
                    if k not in set(a.arm):
                        continue
                    q=paired(a[a.arm.isin((k,ref))],metric,"arm",k,ref)
                    if q:
                        scores.append(dict(domain=domain,stratum=stratum,arm=k,reference=ref,metric=metric,**q))
    pd.DataFrame(scores).to_csv(path/"paired.csv",index=False)
    curve=data.groupby([*META_FIELDS,"lead"]).mse.mean().groupby(
        level=["domain","rate","stratum","arm","lead"]).mean().reset_index()
    curve.to_csv(path/"curves.csv",index=False)
    for (domain,rate,stratum),group in curve.groupby(["domain","rate","stratum"]):
        if domain not in ("rayleigh_benard","source","numerical_cylinder"):
            continue
        x=group[group.arm.isin(LABELS)].pivot(index="lead",columns="arm",values="mse")
        labels={k:v for k,v in LABELS.items() if k in x.columns}
        render(x,labels,path/f"{domain}_{stratum}_r{rate}")


@torch.no_grad()
def evaluate(pool,index,source,models,path,helper,native):
    prepared,record=prepare(pool,index,source,True,helper,native)
    for anchor in ANCHORS:
        output,truth_bounds=[],[]
        for s in slices(len(index),batch=12):
            base=pool[anchor][s]
            y=pool["y"][s]
            tags=[dict(r,anchor=anchor) for r in index.iloc[s].to_dict("records")]
            for ref in (*DATA_FIELDS,HISTORY):
                output.extend(rows(tags,ref,pool[ref][s],y,base))
            for k in (*ARMS,HISTORY_ARM):
                pair=(HISTORY,k) if k==HISTORY_ARM else (anchor,k)
                condition=prepared[pair]
                model,info=models[pair]
                pred=model(condition["f"][s])
                inc=physical(pred,condition["dir"][s])
                actual=pool[pair[0]][s]
                assert inc.mean(2).abs().max()<2e-6 and inc.isfinite().all()
                output.extend(rows(tags,k,actual+inc,y,base))
                st=condition["stat"][s]
                costs=geometry(st,pred).tolist()
                fields=("risk_delta","real_direction_gain","local_hindsight_gain","window_hindsight_gain",
                        "learned_direction_nonnegative_rescale_gain","active_fraction","amplitude","unit_dot","unit_energy")
                truth_bounds.extend(dict(r,arm=k,**dict(zip(fields,v))) for r,v in zip(tags,costs))
                if k=="conditioned":
                    fixed=pred.new_full(pred.shape,info["train_constant"])
                    output.extend(rows(tags,"conditioned_constant",actual+physical(fixed,condition["dir"][s]),y,base))
        scores=pd.DataFrame(output)
        assert len(scores)==len(index)*20*13
        dest=path/anchor
        dest.mkdir(parents=True,exist_ok=True)
        scores.to_csv(dest/"physical_leads.csv.gz",index=False)
        pd.DataFrame(truth_bounds).to_csv(dest/"geometry.csv.gz",index=False)
        summarize(scores,dest)
    return record


def restore(save,seed,steps):
    log=json.loads((save/"fit_receipt.json").read_text())
    assert log["native"]==digest(CHECKPOINT) and log["sources"]==dependencies()
    assert log["train_windows"]==[2199,90] and log["anchors"]==list(ANCHORS)
    models={}
    for k in SPECS:
        key="__".join(k)
        info=log["models"][key]
        file=save/f"{key}.pt"
        assert digest(file)==info["weights"] and info["seed"]==seed and info["updates"]==steps
        model=LocalCoefficient(info["features"]).cuda().eval()
        model.load_state_dict(torch.load(file,map_location="cpu"))
        models[k]=model,info
    log["fit_code"]=log["code"]
    log["code"]=digest(Path(__file__))
    return models,log


def main(output,seed,steps,resume=False):
    device()
    helper=Support()
    hist=XOnlyCenter()
    save=output/str(seed)
    save.mkdir(parents=True,exist_ok=True)
    if resume:
        models,log=restore(save,seed,steps)
        if "fit_files" not in log:
            a,ia,da=load_registered(FIT,hist,helper)
            b,ib,db=load_activity("fit")
            assert log["train_inputs"]==[da,db] and (len(ia),len(ib))==(2199,90)
            log["fit_files"]=sorted(set(zip(ia.domain,ia.file))|set(zip(ib.domain,ib.file)))
            del a,b
        allowed=set(tuple(v) for v in log["fit_files"])
        n=Native()
    else:
        a,ia,da=load_registered(FIT,hist,helper)
        b,ib,db=load_activity("fit")
        n=Native()
        configure()
        assert (len(ia),len(ib))==(2199,90)
        s={v:scales(a,ia,v) for v in (*ANCHORS,HISTORY)}
        allowed=set(zip(ia.domain,ia.file))|set(zip(ib.domain,ib.file))
        first,ra=prepare(a,ia,da,False,helper,n)
        second,rb=prepare(b,ib,db,False,helper,n)
        del a,b
        schedule_=schedule(ia,ib,steps,seed)
        digest_draw=hashlib.sha256(b"".join((i.tobytes()+j.tobytes()) for i,j in schedule_)).hexdigest()
        models={k:train(k,(first,second),(ia,ib),s[k[0]],schedule_,seed,save) for k in SPECS}
        del first,second
        log=dict(code=digest(Path(__file__)),sources=dependencies(),native=digest(CHECKPOINT),draw_hash=digest_draw,
                 anchors=list(ANCHORS),train_windows=[len(ia),len(ib)],train_inputs=[da,db],train_cache=[ra,rb],
                 training_risk=s,models={"__".join(k):v[1] for k,v in models.items()},panels={},
                 fit_files=sorted(allowed),actual_future_only_for_loss=True,free_field_branch=False,
                 inference_no_native_history=True,confirmation_opened=0)
        (save/"fit_receipt.json").write_text(json.dumps(log,indent=2)+"\n")
    for panel in ("activity","canonical"):
        if panel=="activity":
            pool,i,rec=load_activity("development")
        else:
            pool,i,rec=load_registered(VALID,hist,helper)
            i["stratum"]="canonical"
        assert allowed.isdisjoint(zip(i.domain,i.file))
        configure()
        log["panels"][panel]=dict(windows=len(i),input=rec,features=evaluate(pool,i,rec,models,save/panel,helper,n))
        print("Scored",len(i),"observed-only windows.",panel,flush=True)
    (save/"receipt.json").write_text(json.dumps(log,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=OUT)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--steps",type=int,default=600)
    p.add_argument("--resume-evaluation",action="store_true")
    a=p.parse_args()
    main(a.output,a.seed,a.steps,a.resume_evaluation)
