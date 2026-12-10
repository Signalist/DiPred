"""Train matched component-restricted measured residuals and quantify full velocity risk."""

import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired, render
from fit_material import REFERENCES, banks, set_device
from issue_measured import restore as unprojected_checkpoint
from kinematics_data import digest
from measured_attention import (ANCHOR, ARMS as UNPROJECTED, HERE as SUPPORT_RUN, ID, StateReadout,
                                available, batches, choose)
from physical_metrics import rows
from spatial_projector import GradientProjector

HERE=Path(__file__).resolve().parent
OUT=HERE/"records"
ARMS={
    "gradient_native":("gradient","signed_native"),
    "gradient_history":("gradient","signed_history"),
    "remainder_native":("remainder","signed_native"),
    "remainder_history":("remainder","signed_history"),
}


def restrict(p,x,part):
    g=p(x)
    return g if part=="gradient" else x-g


def metrics(e,d):
    dims=(1,2,3,4)
    return torch.stack([e.square().mean(dims),(e-d).square().mean(dims),
                        d.square().mean(dims),(e*d).mean(dims)],dim=-1).cpu().numpy()


def predict(m,inp,arm):
    return torch.cat([m(*(f[j:j+16] for f in inp),arm)[0] for j in range(0,len(inp[0]),16)])


@torch.inference_mode()
def decomposition(projection,models,pack,index,features,out):
    residual=pack["y"]-pack[ANCHOR]
    columns=["base_mse","mse","energy","dot"]
    all_data=[]
    audits=[]
    for dy in (.5,1.,2.):
        op=projection if dy==1 else GradientProjector(dy).cuda()
        state=op.check(residual)
        assert max(state.values())<2e-6,state
        audits.append(dict(dy_dx=dy,**state))
        truth=op.split(residual)
        baseline=metrics(residual,torch.zeros_like(residual))[:,0]
        for arm,m in models.items():
            d=predict(m,features[arm],arm)
            p=op.split(d)
            relations=[metrics(e,delta) for e,delta in zip(truth,p)]
            assert np.allclose(relations[0]+relations[1],metrics(residual,d),rtol=2e-5,atol=2e-9)
            for part,arr in zip(("gradient","remainder"),relations):
                f=pd.DataFrame(arr,columns=columns)
                f["component_fraction"]=f.base_mse/baseline
                all_data.append(pd.concat([index[list(ID)].reset_index(drop=True),f],axis=1).assign(
                    arm=arm,part=part,dy_dx=dy))
    a=pd.concat(all_data,ignore_index=True)
    a.to_csv(out/"frozen_decomposition.csv.gz",index=False)
    f=a.groupby(["panel","stratum","dy_dx","arm","part","file"])[columns+["component_fraction"]].mean()
    f.groupby(level=[0,1,2,3,4]).mean().reset_index().to_csv(out/"frozen_decomposition_summary.csv",index=False)
    (out/"operator_checks.json").write_text(json.dumps(audits,indent=2)+"\n")
    fraction=a[a.dy_dx.eq(1)].groupby("part").base_mse.mean()
    assert (fraction/fraction.sum()).min()>=.1
    return audits


def fit(out,head,fields,y,v,sched,study,projection,step_ids):
    part,arm=ARMS[head]
    torch.manual_seed(42)
    m=StateReadout().cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=.0015,weight_decay=.0005)
    trace,weight={},{}
    hashed=hashlib.sha256()
    start=perf_counter()
    for step,j in enumerate(sched,1):
        hashed.update(j.astype(np.int64).tobytes())
        raw,z,_=m(*(f[j] for f in fields),arm)
        d=restrict(projection,raw,part)
        point=v[j]+d
        if step==1:
            assert torch.equal(point,v[j])
        errors=(point-y[j]).square().mean((1,3,4))
        objective=errors.mean()/study
        opt.zero_grad(set_to_none=True)
        objective.backward()
        g=torch.nn.utils.clip_grad_norm_(m.parameters(),3.)
        internal=m.state.weight_hh.grad.norm()
        support=m.key.weight.grad.norm()
        if step==3:
            assert min(float(internal),float(support))>0
        opt.step()
        with torch.no_grad():
            record=torch.stack((objective,g,internal,support,z.var(1).mean(),d.square().mean(),errors.mean(),
                                errors[:,0].mean(),errors[:,:5].mean(),errors[:,-5:].mean())).cpu().tolist()
            assert np.isfinite(record).all()
        trace[step]=record
        if step in step_ids:
            f=out/f"{head}_{step}.pt"
            torch.save(m.state_dict(),f)
            weight[str(step)]=digest(f)
            print(head,step,"seconds",round(perf_counter()-start,2),"physical training MSE",record[6],flush=True)
    labels=("loss","gradient","state_gradient","support_gradient","state_variance","energy","mse","first","early5","late5")
    pd.DataFrame.from_dict(trace,orient="index",columns=labels).to_csv(out/f"{head}_training.csv",index_label="update")
    return dict(weights=weight,params=sum(x.numel() for x in m.parameters()),draws_sha256=hashed.hexdigest(),
                exact_zero_start=True,step3_state_and_support_gradient=trace[3][2:4])


@torch.inference_mode()
def evaluate(out,held,index,features,projection,step_ids,old_root,rec):
    rows_=[]
    targets,center=held["y"],held[ANCHOR]
    meta=index.to_dict("records")
    for step in step_ids:
        for head,(part,arm) in ARMS.items():
            m=StateReadout().cuda().eval()
            f=out/f"{head}_{step}.pt"
            assert digest(f)==rec[head]["weights"][str(step)]
            m.load_state_dict(torch.load(f,map_location="cpu",weights_only=True))
            d=restrict(projection,predict(m,features[arm],arm),part)
            rows_.extend(dict(r,checkpoint=step) for r in rows(meta,head,center+d,targets,center))
    old=pd.read_csv(old_root/"physical_leads.csv.gz",low_memory=False)
    old=old[old.arm.isin((*REFERENCES,"signed_native","signed_history","motion_native","mispaired_native","signed_parallel"))]
    raw=pd.concat((old,pd.DataFrame(rows_)),ignore_index=True)
    assert len(raw)==90*20*2*(len(ARMS)+len(UNPROJECTED)+len(REFERENCES))
    assert not raw.duplicated([*ID,"checkpoint","arm","lead"]).any()
    raw.to_csv(out/"physical_leads.csv.gz",index=False)
    return raw


def summary(out,score):
    metrics=("mse","first","early5","late5","dynamic","mean_field","lag1","lag4","energy","dot")
    raw=score.assign(first=score.mse.where(score.lead.eq(1)),early5=score.mse.where(score.lead.le(5)),
                     late5=score.mse.where(score.lead.ge(16)))
    keys=["panel","stratum","checkpoint","role","domain","rate","file","arm"]
    f=raw.groupby(keys)[list(metrics)].mean().reset_index()
    f.to_csv(out/"physical_files.csv",index=False)
    compare={
        "gradient_native":("gradient_history","remainder_native","signed_native",ANCHOR,"native","ordinary_logit"),
        "remainder_native":("remainder_history","gradient_native","signed_native",ANCHOR,"native","ordinary_logit"),
        "gradient_history":("signed_history",ANCHOR),"remainder_history":("signed_history",ANCHOR)}
    result=[]
    for (panel,stratum,step),g in f.groupby(keys[:3]):
        for arm,refs in compare.items():
            for ref in refs:
                t=g[g.arm.isin((arm,ref))]
                for metric in metrics[:8]:
                    est=paired(t,metric,"arm",arm,ref)
                    means=t.groupby("arm")[metric].mean()
                    result.append(dict(panel=panel,stratum=stratum,checkpoint=step,arm=arm,reference=ref,metric=metric,
                                       physical=means[arm],reference_physical=means[ref],**est))
    pd.DataFrame(result).to_csv(out/"paired.csv",index=False)
    curve=raw.groupby([*keys,"lead"]).mse.mean().groupby(
        level=["panel","stratum","checkpoint","arm","lead"]).mean().reset_index()
    curve.to_csv(out/"curves.csv",index=False)
    display=dict(native="Native DiPred",simple_refit="Frozen SimpleRes",signed_native="Unrestricted Native query",
                 gradient_native="Gradient, Native",gradient_history="Gradient, history",
                 remainder_native="Remainder, Native",remainder_history="Remainder, history")
    for (panel,stratum),z in curve[curve.checkpoint.eq(curve.checkpoint.max())].groupby(["panel","stratum"]):
        render(z.pivot(index="lead",columns="arm",values="mse"),display,out/f"{panel}_{stratum}")


def main():
    set_device()
    OUT.mkdir(exist_ok=True)
    old=SUPPORT_RUN/"screen"/"42"
    source=json.loads((old/"receipt.json").read_text())
    p,ix,ids=banks()
    fit_data,fi=choose(p,ix,"fit")
    held,hi=choose(p,ix,"development")
    assert len(fi)==source["fit_windows"]==961 and len(hi)==source["held_windows"]==90
    assert set(fi.file).isdisjoint(set(hi.file))
    projection=GradientProjector().cuda()
    arms=("signed_native","signed_history","motion_native")
    f={k:available(fit_data,k) for k in arms[:2]}
    h={k:available(held,k) for k in arms}
    models={k:unprojected_checkpoint(k,old,720) for k in arms}
    checks=decomposition(projection,models,held,hi,h,OUT)
    sched=batches(fi,42,720)
    step_ids=(360,720)
    fitted={arm:fit(OUT,arm,f[typ],fit_data["y"],fit_data[ANCHOR],sched,source["training_risk_scale"],
                    projection,step_ids) for arm,(_,typ) in ARMS.items()}
    assert all(u["draws_sha256"]==source["training"]["signed_native"]["draws_sha256"] for u in fitted.values())
    assert all(u["params"]==source["training"]["signed_native"]["parameters"] for u in fitted.values())
    raw=evaluate(OUT,held,hi,h,projection,step_ids,old,fitted)
    summary(OUT,raw)
    rec=dict(code=digest(Path(__file__)),operator_code=digest(HERE/"spatial_projector.py"),sources=ids,
             prior_unrestricted_receipt=digest(old/"receipt.json"),operator_checks=checks,
             training=fitted,physical_leads=len(raw),new_native_calls_offline=0,proof_files_opened=0,
             fit_windows=len(fi),held_original_files=hi.file.nunique(),held_windows=len(hi))
    (OUT/"receipt.json").write_text(json.dumps(rec,indent=2)+"\n")
    print("Verified orthogonal projection on actual measured residuals and scored",len(raw),"physical leads.")


if __name__=="__main__":
    main()
