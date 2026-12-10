"""Cross the frozen forecast center with Native or history increments on matched controlled files."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analogue import describe, patch_vector
from analyze_alignment import paired, render
from balance_leads import real_clock, risks
from fit_material import REFERENCES, banks, set_device
from kinematics_data import digest
from learned_basis import HISTORY
from neural_frozen_archive import (HERE as FROZEN_TEST, NEURAL, cache_file, read, require,
                                   source_paths, weights)
from physical_metrics import rows
from projected_phase import short_issues
from episode_data import Support
from residual_neural import Corrector, STRONG, assemble, batches, context, frame_context, slice_fields

HERE=Path(__file__).resolve().parent
OUT=HERE/"records"
SEEDS=(42,7,109)
ARMS={
    "history_base_native":("native_recurrent","native_recurrent"),
    "history_base_history":("history_recurrent","history_recurrent"),
    "history_base_displaced":("displaced_recurrent","displaced_recurrent"),
    "history_base_parallel":("history_recurrent","native_parallel"),
}
PREVIOUS={
    "native_recurrent":"issued_base_native",
    "history_recurrent":"issued_base_history",
    "displaced_recurrent":"issued_base_displaced",
    "native_parallel":"issued_base_parallel",
}
METRICS=("mse","dynamic","mean_field","lag1","lag4","first","early5","late5","fluctuation","fluct_corr","energy","dot")
KEY=("role","domain","file","rate","boundary","origin","member")


def observed(x,support):
    past=x.diff(dim=2)
    early=patch_vector(past[:,:,:9]).square().mean(-1,keepdim=True).sqrt().clamp_min(1e-7)
    late=patch_vector(past[:,:,-9:]).square().mean(-1,keepdim=True).sqrt().clamp_min(1e-7)
    signal=patch_vector(x-x.mean(2,keepdim=True)).square().mean(-1,keepdim=True).sqrt().clamp_min(5e-6)
    a=torch.cat(((early*late).sqrt().log(),.5*(late/early).log()),dim=-1)
    last=x[:,:,-1:]
    packs=(last,x[:,:,-6:-5]-last,support[:,:,:4],support[:,:,4:8],support[:,:,8:12])
    features=torch.cat([describe(v,False)/signal for v in packs],dim=-1).asinh()
    return torch.cat((a,features),dim=-1).transpose(0,1)


def design(d, old_check=True):
    s=observed(d["x"],d["support"])
    if old_check:
        assert torch.equal(s,context(d))
    history={k:d[k] for k in ("x",HISTORY,"empirical")}
    h=frame_context(history,"history_recurrent",s)
    c={"history_recurrent":h}
    for name in ("native_recurrent","displaced_recurrent"):
        if "native" in d:
            c[name]=frame_context(d,name,s)
    return c


def train(folder,bank,index,inputs,seed,scale,w):
    order=batches(index,720,seed)
    trained={}
    for name,(key,arm) in ARMS.items():
        torch.manual_seed(seed)
        m=Corrector().cuda()
        trace=[]
        recorded=hashlib.sha256()
        for stage,draw in enumerate((order[:360],order[360:])):
            opt=torch.optim.AdamW(m.parameters(),lr=.0015,weight_decay=.0005)
            for j,counts in enumerate(draw,1):
                recorded.update(counts.astype(np.int64).tobytes())
                d,z=m(*slice_fields(inputs[key],counts),arm)
                center=bank[HISTORY][counts]
                point=center+d
                if stage==0 and j==1:
                    assert torch.equal(point,center)
                error=(point-bank["y"][counts]).square().mean((1,3,4))
                weighted=error if stage==0 else error*w[counts]
                loss=(weighted/scale[counts,None]).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                total=torch.nn.utils.clip_grad_norm_(m.parameters(),3.)
                recurrent=m.state.weight_hh.grad.norm()
                if stage==0 and j==3:
                    assert float(recurrent)>0
                opt.step()
                with torch.no_grad():
                    info=torch.stack((loss,total,recurrent,z.var(dim=1).mean(),d.square().mean(),
                                      error.mean(),error[:,0].mean(),error[:,:5].mean(),error[:,-5:].mean())).cpu().tolist()
                assert np.isfinite(info).all()
                trace.append([stage*360+j,*info])
        path=folder/f"{name}.pt"
        torch.save(m.state_dict(),path)
        labels=("update","loss","gradient","state_gradient","state_var","energy","mse","first","early5","late5")
        pd.DataFrame(trace,columns=labels).to_csv(folder/f"{name}_training.csv",index=False)
        trained[name]=dict(weights=digest(path),draws_sha256=recorded.hexdigest(),updates=len(order),
                           presentations=sum(map(len,order)),parameters=sum(p.numel() for p in m.parameters()),
                           exact_zero_start=True,step3_state_gradient=trace[2][3])
        print(seed,name,"finished",len(trace),"updates",flush=True)
    assert len({v["draws_sha256"] for v in trained.values()})==1
    return trained


@torch.inference_mode()
def predict(model,f,arm):
    n=len(f[0])
    return torch.cat([model(*(x[i:i+12] for x in f),arm)[0] for i in range(0,n,12)])


def restore(path,expected):
    m=Corrector().cuda().eval()
    m.load_state_dict(torch.load(require(path,expected),map_location="cpu",weights_only=True))
    return m


@torch.inference_mode()
def issue(bank,design_,weight_table,source_models,old=None):
    result={k:bank[k] for k in REFERENCES}
    for seed,v in weight_table.items():
        for n,(f,a) in ARMS.items():
            model=restore(OUT/seed/f"{n}.pt",v[n]["weights"])
            result[f"{n}__{seed}"]=bank[HISTORY]+predict(model,design_[f],a)
        if old is None:
            for arm,n in PREVIOUS.items():
                spec=source_models[seed][arm]
                model=restore(NEURAL/spec["path"],spec["sha256"])
                f="native_recurrent" if arm=="native_parallel" else arm
                result[f"{n}__{seed}"]=bank[STRONG]+predict(model,design_[f],arm)
        else:
            for arm,n in PREVIOUS.items():
                result[f"{n}__{seed}"]=old[f"{arm}__{seed}"].cuda()
            for mode in ("native_material","history_standalone"):
                result[f"{mode}__{seed}"]=old[f"{mode}__{seed}"].cuda()
    return result


def registry():
    src,sha,target,target_sha=source_paths()
    cache=read(FROZEN_TEST/"issue.json")
    assert cache["source_issue_sha256"]==sha and cache["target_opened_for_issue"] is False
    old=torch.load(require(src,sha),map_location="cpu",weights_only=False)
    newer=torch.load(require(cache_file(),cache["cache_sha256"]),map_location="cpu",weights_only=False)
    assert old["rows"]==newer["rows"]
    assert all(q["steps"]==[99,66,33,0] for q in old["rows"])
    x=old["x"].cuda()
    d=dict(x=x,support=short_issues(x,Support()),**{k:old["prediction"][k].cuda() for k in REFERENCES})
    return d,pd.DataFrame(old["rows"]),dict(old["prediction"],**newer["prediction"]),target,target_sha


def table(name,index,y,p,base):
    entries=[]
    keys=index[list(KEY)].to_dict("records")
    for label,v in p.items():
        arm,*seed=label.split("__",1)
        tag=int(seed[0]) if seed else 0
        entries.extend(dict(r,seed=tag,panel=name) for r in rows(keys,arm,v,y,base))
    return pd.DataFrame(entries)


def reports(raw):
    assert not raw.duplicated([*KEY,"panel","arm","seed","lead"]).any()
    assert (raw.groupby([*KEY,"panel","arm","seed"]).lead.size()==20).all()
    raw.to_csv(OUT/"physical_leads.csv.gz",index=False)
    q=raw.assign(first=raw.mse.where(raw.lead.eq(1)),early5=raw.mse.where(raw.lead.le(5)),
                 late5=raw.mse.where(raw.lead.ge(16)))
    levels=["panel","role","domain","file","rate","arm"]
    f=q.groupby([*levels,"seed"])[list(METRICS)].mean().groupby(level=levels).mean().reset_index()
    f.to_csv(OUT/"files.csv",index=False)
    subset=q[(q.rate.eq(1)&q.lead.mod(2).eq(0))|(q.rate.eq(2)&q.lead.le(10))]
    t=subset.groupby([*levels,"seed"]).mse.mean().groupby(level=levels).mean().reset_index()
    result=[]
    plan={
        "history_base_history":[HISTORY,"issued_base_history","issued_base_native","history_base_parallel",
                                "history_base_native","history_base_displaced",STRONG,"history_standalone",
                                "native_material","simple_refit","fforma6","empirical"],
        "history_base_native":["history_base_history","history_base_displaced",HISTORY,"issued_base_native",STRONG],
        "issued_base_native":["issued_base_history","issued_base_displaced","issued_base_parallel",STRONG],
    }
    for label,v in (("whole",f),("common_clock",t)):
        for (panel,rate),g in v.groupby(["panel","rate"]):
            for arm,refs in plan.items():
                for ref in refs:
                    a=g[g.arm.isin((arm,ref))]
                    if a.arm.nunique()!=2:
                        continue
                    for metric in ("mse","first","early5","late5","dynamic","lag1","lag4") if label=="whole" else ("mse",):
                        est=paired(a,metric,"arm",arm,ref)
                        means=a.groupby("arm")[metric].mean()
                        result.append(dict(panel=panel,rate=rate,test=label,arm=arm,reference=ref,metric=metric,
                                           mean_mse=means[arm],reference_mse=means[ref],**est))
    pd.DataFrame(result).to_csv(OUT/"paired.csv",index=False)
    curves=raw.groupby([*levels,"lead","seed"]).mse.mean().groupby(level=[*levels,"lead"]).mean().groupby(
        level=["panel","rate","arm","lead"]).mean().reset_index()
    curves.to_csv(OUT/"curves.csv",index=False)
    labels=dict(native="Native DiPred",simple_refit="SimpleRes",prior_final="Frozen Native-dependent point",
                strong_state_history="Frozen history point",history_base_history="History-only state",
                history_base_native="Native query on history point",issued_base_native="Native point and query",
                issued_base_history="Native point, history query",history_base_parallel="History-only parallel")
    for (panel,rate),g in curves.groupby(["panel","rate"]):
        render(g.pivot(index="lead",columns="arm",values="mse"),labels,OUT/f"{panel}_rate{rate}")


def main():
    set_device()
    OUT.mkdir(exist_ok=True)
    models=weights()
    packs,index,source=banks()
    (fit,fi),(dev,di)=assemble(packs,index)
    filter_=di.domain.eq("numerical_controlled_cylinder").to_numpy()
    dev={k:v[filter_] for k,v in dev.items()}
    di=di[filter_].reset_index(drop=True)
    assert len(di)==48 and di.file.nunique()==6 and not set(fi.file)&set(di.file)
    real_clock(di,dev)
    risk=risks(fit[STRONG],fit["y"],fi)
    w=risk.clip(lower=1e-9).pow(-.5)
    w=w.div(w.mean(axis=1),axis=0)
    weight=torch.tensor(w.reindex(fi.rate).to_numpy(),device="cuda",dtype=torch.float32)
    scale=torch.tensor(risk.mean(axis=1).reindex(fi.rate).to_numpy(),device="cuda",dtype=torch.float32)
    inputs=design(fit)
    used={}
    for seed in SEEDS:
        folder=OUT/str(seed)
        folder.mkdir(exist_ok=True)
        used[str(seed)]=train(folder,fit,fi,inputs,seed,scale,weight)
        (folder/"weights.json").write_text(json.dumps(used[str(seed)],indent=2)+"\n")
    first=issue(dev,design(dev),used,models)
    external,ei,old,path,tag=registry()
    assert len(ei)==36 and ei.file.nunique()==9 and not set(fi.file)&set(ei.file)
    second=issue(external,design(external),used,models,old)
    target=torch.load(require(path,tag),map_location="cpu",weights_only=False)
    for k in KEY:
        assert ei[k].tolist()==[v[k] for v in target["rows"]]
    assert torch.equal(target["y"][::2,:,1::2],target["y"][1::2,:,:10])
    reports(pd.concat((table("source_held",di,dev["y"],first,dev[HISTORY]),
                       table("registered_replay",ei,target["y"].cuda(),second,external[HISTORY])),ignore_index=True))
    rec=dict(code=digest(Path(__file__)),sources=source,source_issued_head_weights=models,training=used,
             original_loss_scale=risk.mean(1).to_dict(),lead_weights=w.to_dict(),fit_windows=len(fi),
             fit_files=fi.file.nunique(),source_windows=len(di),replay_windows=len(ei),
             exact_physical_clock_verified=True, confirmation_opened=0, native_calls_train_or_scoring=0)
    (OUT/"receipt.json").write_text(json.dumps(rec,indent=2)+"\n")
    print("Scored both frozen anchoring alternatives on 6 + 9 original controlled files.",flush=True)


if __name__=="__main__":
    main()
