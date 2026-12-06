"""Grouped out-of-file calibration and separately frozen transfer readout."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired, render
from fit_material import HISTORY, LABELS, set_device
from kinematics_data import digest
from material import ANCHOR
from physical_metrics import rows

from extract import BASELINES, CACHE, HERE, MODELS
from features import CHUNKS, MODES
from risk_model import FOLDS, SEEDS, blocks, case_weights, fit, predict, risk, schedule, simplex_optimal

OUT=HERE/"screen"
POINTS=(*BASELINES,*MODELS)
CONSTANTS=("fixed_global","fixed_block","fixed_history_only")
ORACLES=("oracle_window","oracle_block")
DIAGNOSTICS=("mse","dynamic","mean_field","lag1","lag4","first","early5","late5","lag1_boundary","lag1_inside",
             "fluct_corr","energy","dot","native_weight","history_weight")


def read():
    inv=json.loads((HERE/"extract.json").read_text())
    assert inv["extract"]==digest(HERE/"extract.py") and inv["feats"]==digest(HERE/"features.py")
    data=[]
    for key in ("development","extension"):
        info=inv["cache"][key]
        p=CACHE/info["file"]
        assert digest(p)==info["sha256"]
        item=torch.load(p,map_location="cpu",weights_only=False)
        item["table"]=pd.DataFrame(item["meta"])
        if key=="extension":
            item["table"]["panel"]=item["table"].panel.astype(str)
        data.append(item)
    assert len(data[0]["meta"])==414 and len(data[1]["meta"])==36
    return (*data,inv)


def accumulate(cases,over,labels,device):
    stat_all=cases["stats"].to(device)
    t=cases["table"]
    c=blocks(stat_all)
    held=blocks(over["stats"].to(device))
    feats={k:v.to(device) for k,v in cases["feats"].items()}
    extra={k:v.to(device) for k,v in over["feats"].items()}
    assert all(torch.isfinite(q).all() for q in feats.values())
    n,a,_=c.shape
    m=len(over["meta"])
    predictions={k:torch.empty(len(SEEDS),n,a,2,device=device)
                 for k in (*MODES,*CONSTANTS,*ORACLES)}
    outside={k:torch.empty(len(SEEDS),m,a,2,device=device) for k in predictions}
    archived={}
    for fno in (*range(FOLDS),"all"):
        dst=np.arange(n) if fno=="all" else np.flatnonzero(labels==fno)
        idx=np.arange(n) if fno=="all" else np.flatnonzero(labels!=fno)
        q=c[idx]
        keys,scales=case_weights(stat_all[idx],t.iloc[idx].reset_index(drop=True))
        weighted=lambda a: (a*keys[:,None,None]).mean(0)
        fixed = simplex_optimal(weighted(q))
        whole = simplex_optimal((stat_all[idx]*keys[:,None,None]).mean((0,1)))
        h=weighted(q)
        coeff=(h[...,4]/h[...,1].clamp_min(1e-13)).clamp(0,1)
        h_only=torch.stack((coeff,torch.zeros_like(coeff)),dim=-1)
        shared=dict(fixed_global=whole.expand(a,2).float(),fixed_block=fixed.float(),fixed_history_only=h_only.float())
        group=dict(centers={k:v.cpu() for k,v in shared.items()},risk_scales=scales,feedback={}
                   ,fit_windows=len(idx),fit_original_files=t.iloc[idx].groupby(["domain","file"]).ngroups,
                    application="extension" if fno=="all" else f"old-fold-{fno}")
        for si,s in enumerate(SEEDS):
            if fno=="all":
                for key,measure in shared.items():
                    outside[key][si]=measure
            else:
                for key,measure in shared.items():
                    predictions[key][si,dst]=measure
            for mode in MODES:
                result=fit(feats[mode][idx],q,keys,mode,s)
                group["feedback"][f"{mode}/{s}"]=result
                if fno=="all":
                    outside[mode][si]=predict(result,extra[mode],mode)
                else:
                    predictions[mode][si,dst]=predict(result,feats[mode][dst],mode)
        archived[str(fno)]=group
        print(fno,"fitted prior-issue probability heads",group["fit_original_files"],"files",flush=True)
    for store,z,series in ((predictions,c,stat_all),(outside,held,over["stats"].to(device))):
        store["oracle_window"][:]=simplex_optimal(series.mean(1))[:,None]
        store["oracle_block"][:]=simplex_optimal(z)
        for v in store.values():
            assert torch.isfinite(v).all() and v.min()>=0 and v.sum(-1).max()<1.000001
        assert store["only_history"][...,1].count_nonzero().item()==0
    return {k:v.cpu() for k,v in predictions.items()},{k:v.cpu() for k,v in outside.items()},archived


def candidate(fields,coeff):
    base=fields[ANCHOR]
    p,h=fields[MODELS[1]],fields[MODELS[0]]
    season=torch.repeat_interleave(coeff,torch.tensor(CHUNKS,device=coeff.device),dim=1)
    scale=lambda v: v[:,None,:,None,None]
    return base+scale(season[...,0])*(h-base)+scale(season[...,1])*(p-base)


def physical(meta, arm, pred, truth, anchor, alpha=None):
    values=rows(meta,arm,pred,truth,anchor)
    dd=(pred-truth).diff(dim=2).square().mean((1,3,4))
    idx=torch.tensor(np.cumsum(CHUNKS)[:-1]-1)
    where=list(set(range(19))-set(idx.tolist()))
    boundary=dd[:,idx].mean(1).tolist()
    inside=dd[:,where].mean(1).tolist()
    tensor=torch.repeat_interleave(alpha,torch.tensor(CHUNKS),dim=1).tolist() if alpha is not None else None
    for i,v in enumerate(values):
        case,lead=divmod(i,20)
        v["lag1_boundary"],v["lag1_inside"]=boundary[case],inside[case]
        if tensor is not None:
            v["history_weight"],v["native_weight"]=tensor[case][lead]
        else:
            v["history_weight"],v["native_weight"]=(np.nan,np.nan)
    return values


def evaluate(payload,coeff,fold):
    all_=[]
    facts=[]
    fields=payload["fields"]
    p=payload["table"]
    for mode in POINTS:
        point=physical(payload["meta"],mode,fields[mode],fields["y"],fields[ANCHOR])
        all_.append(pd.DataFrame(point).assign(seed=0))
    for k,v in coeff.items():
        for si,s in enumerate(SEEDS if k in MODES else (0,)):
            weight=v[si]
            pred=candidate(fields,weight)
            actual=physical(payload["meta"],k,pred,fields["y"],fields[ANCHOR],weight)
            computed=risk(payload["stats"],torch.repeat_interleave(weight.double(),torch.tensor(CHUNKS),dim=1))
            risk1=(pred-fields["y"]).square().mean((1,3,4)).double()
            assert torch.allclose(computed,risk1,rtol=.00002,atol=3e-9)
            all_.append(pd.DataFrame(actual).assign(seed=s))
            u=risk(blocks(payload["stats"]),weight.double())
            for j,(idx,cross,histonly) in enumerate(zip(payload["meta"],u,blocks(payload["stats"]))):
                hval=risk(histonly,torch.stack((weight[j,:,0],torch.zeros_like(weight[j,:,1])),dim=-1))
                signed=risk(histonly,torch.tensor([0.,1.]))<risk(histonly,torch.tensor([1.,0.]))
                for k0,regime in enumerate(weight[j].tolist()):
                    facts.append(dict(idx,block=k0,arm=k,seed=s,h_weight=regime[0],m_weight=regime[1],
                                      conditional_net_mse=float(cross[k0]-hval[k0]),
                                      m_lower_than_h=bool(signed[k0]),fold=int(fold[j])))
    return pd.concat(all_,ignore_index=True),pd.DataFrame(facts)


def reduce(t):
    keys=["role","domain","file","rate","member","origin","panel","stratum","seed","arm"]
    source=t.assign(first=t.mse.where(t.lead.eq(1)),early5=t.mse.where(t.lead.le(5)),late5=t.mse.where(t.lead.ge(16)))
    return source.groupby(keys)[list(DIAGNOSTICS)].mean().reset_index()


def comparisons(raw,where):
    source=dict(LABELS,signed="Signed calibration",motion="Observed motion",
            no_support="No observed errors",fixed_block="Fixed block mix",
            fixed_global="Fixed whole-window mix",only_history="History action",
            oracle_block="Ideal block mix",oracle_window="Ideal window mix")
    targets=reduce(raw)
    keys=["role","domain","file","rate","panel","stratum","arm"]
    per_seed=targets.groupby(keys+["seed"])[list(DIAGNOSTICS)].mean().reset_index()
    per_seed.to_csv(where/"files_each_seed.csv.gz",index=False)
    cases=per_seed.groupby(keys)[list(DIAGNOSTICS)].mean().reset_index()
    cases.to_csv(where/"files_seed_mean.csv.gz",index=False)
    dedicated=("mse","dynamic","first","early5","late5","lag1","lag4","lag1_boundary","lag1_inside")
    report=[]
    for (panel,dom,stratum),g in cases.groupby(["panel","domain","stratum"]):
        for arm in ("signed","motion","fixed_block","oracle_block","oracle_window","only_history"):
            for ref in sorted(set(g.arm)-{arm}):
                q=g[g.arm.isin((arm,ref))]
                for metric in dedicated:
                    effect=paired(q,metric,"arm",arm,ref)
                    if effect:
                        report.append(dict(panel=panel,domain=dom,stratum=stratum,arm=arm,reference=ref,metric=metric,**effect))
    pd.DataFrame(report).to_csv(where/"paired.csv",index=False)
    abs_=cases.groupby(["panel","domain","stratum","file","arm"])[list(DIAGNOSTICS)].mean()
    abs_.groupby(level=["panel","domain","stratum","arm"]).mean().to_csv(where/"absolute.csv")
    by_file=raw.groupby(["panel","domain","stratum","file","rate","arm","lead","seed"]).mse.mean()
    by_file=by_file.groupby(level=["panel","domain","stratum","file","rate","arm","lead"]).mean()
    by_file=by_file.groupby(level=["panel","domain","stratum","file","arm","lead"]).mean()
    curves=by_file.groupby(level=["panel","domain","stratum","arm","lead"]).mean().reset_index()
    curves.to_csv(where/"curves.csv",index=False)
    for groups,g in curves.groupby(["panel","domain","stratum"]):
        names=("native",ANCHOR,"prior_final",HISTORY,"native_material","fixed_block","signed","motion")
        r=g.pivot(index="lead",columns="arm",values="mse")
        render(r,{k:source[k] for k in names},where/("_".join(groups)))
    return len(targets)


def main():
    set_device()
    OUT.mkdir(exist_ok=True)
    a,b,inv=read()
    labels,folds=schedule(a["table"])
    folds.to_csv(OUT/"file_folds.csv",index=False)
    seen=set(zip(a["table"].file,a["table"].domain))
    external=set(zip(b["table"].file,b["table"].domain))
    assert not seen.intersection(external)
    w,v,weights=accumulate(a,b,labels,torch.device("cuda"))
    file=OUT/"fit_weights.pt"
    torch.save(weights,file)
    pd.DataFrame([dict(fold=k,model=tag,update=item[0],risk=item[1],feature_grad=item[2],mean_native=item[3])
                  for k,u in weights.items() for tag,n in u["feedback"].items() for item in n["trace"]]
                 ).to_csv(OUT/"learning_trace.csv",index=False)
    raw_data=[]
    events=[]
    count={}
    for n,packet,w,meta in (("development",a,w,labels),("extension",b,v,np.full(len(b["meta"]),-1))):
        raw,choice=evaluate(packet,w,meta)
        raw["cohort"]=n
        choice["cohort"]=n
        raw_data.append(raw)
        events.append(choice)
        count[n]=len(raw)
    total=pd.concat(raw_data,ignore_index=True)
    panel=pd.concat(events,ignore_index=True)
    total.to_csv(OUT/"physical_leads.csv.gz",index=False)
    panel.to_csv(OUT/"choices.csv.gz",index=False)
    comparisons(total,OUT)
    details=dict(code=digest(Path(__file__)),features=digest(HERE/"features.py"),risk_model=digest(HERE/"risk_model.py"),
                 extract=digest(HERE/"extract.json"),model=digest(file),original=inv,seed=list(SEEDS),
                 fold_seed_size={k:v["fit_windows"] for k,v in weights.items()},data_rows=count,
                 fits=5*len(MODES)*len(SEEDS),steps=240,added_native_calls=0,
                 candidate_step=720,previously_used_cohorts=True,confirmation_files_opened=0)
    (OUT/"receipt.json").write_text(json.dumps(details,indent=2)+"\n")
    print("Completed grouped calibration and scoped transfer evaluation.",count,flush=True)


if __name__=="__main__":
    main()
