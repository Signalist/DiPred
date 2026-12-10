"""Evaluate free versus supplied-state residual transition probes on recorded physical windows."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired
from episode_data import Support
from fit_modal import weights
from history_basis import native_defaults
from kinematics_data import device, digest
from local_data import load_pool
from physical_metrics import rows
from projected_phase import report, select, slices, weighting
from readout_data import FIT, VALID
from signed_transition import ARMS, LIMIT, design, freeze_inputs, previous_errors, regularized, tiles, untile


HERE = Path(__file__).resolve().parent
OUT = HERE/"screen"
MODES = ("observed","ordinary","strong_history")
LABELS = dict(native="Native DiPred",simple_refit="SimpleRes refit",fixed="Frozen centre",
              prior_final="Strong point",ordered="Ordered transition",mispaired="Wrong-time successors",
              isotropic="Isotropic transition",motion="Observed motion",current="No state")
HEADS = ("free","teacher")
METRICS = ("mse","dynamic","lag1","mean_field","energy","dot")


def trials(data,s,helper,verify=False):
    x,h,c,b,y = (data[k][s] for k in ("x","h","combo","native","y"))
    for mode in MODES:
        z,driver,a,centre = freeze_inputs(mode,x,h,c,b,helper,verify=verify)
        truth = x[:,:,16:] if mode=="observed" else y
        yield mode, z,driver,a,centre,truth


def features(mode,kind,known,driver,transition,prev):
    f = design(known,driver,transition,prev if kind=="teacher" else None)
    if kind=="free" and mode!="observed":
        f = f-f.mean(3,keepdim=True)
    if kind=="teacher":
        f = f[:,:,:,1:]
    return f


def response(residual,kind):
    f = tiles(residual)
    return f[:,:,:,1:] if kind=="teacher" else f


def construct(features,y,factor):
    n,d = len(features),features.shape[-1]
    a = (features.reshape(n,-1,d)*factor[:,None,None]).reshape(-1,d)
    b = (y.reshape(n,-1,1)*factor[:,None,None]).reshape(-1,1)
    g = a.transpose(-1,-2)
    return (g@a).double(),(g@b).double()


@torch.inference_mode()
def fit(pools,indexes,helper):
    scaling = weights(pools[0],indexes[0])
    models={}
    receipt = []
    norm = {k:[] for k in ARMS[:-1]}
    for data,index,mass in zip(pools,indexes,(.6,.4)):
        selected_weight = weighting(index,scaling,mass)
        for s in slices(len(index),batch=12):
            for mode,z,driving,a,c,y in trials(data,s,helper,verify=s.start==0):
                residual = y-c
                observed = previous_errors(residual)
                w = residual.new_tensor(selected_weight[s]).sqrt()
                for kind in HEADS:
                    truth = response(residual,kind)
                    for arm in ARMS:
                        f = features(mode,kind,z,driving,a.get(arm),observed)
                        g,rhs = construct(f,truth,w)
                        old = models.get((mode,kind,arm),(0,0))
                        models[mode,kind,arm] = (old[0]+g,old[1]+rhs)
                if mode=="ordinary":
                    for k,v in a.items():
                        d = torch.linalg.matrix_norm(v,ord=2,dim=(-2,-1))
                        norm[k].append(float(d.max()))
        receipt.append(dict(windows=len(index),mass=mass))
        print("Fit both conditional and free readouts on",len(index),"real windows",flush=True)
    wout = {}
    for k,(g,y) in models.items():
        wout[k] = torch.linalg.solve(regularized(g,.02),y).flatten().float()
        assert wout[k].isfinite().all()
    return wout,scaling,receipt,{k:max(v) for k,v in norm.items()}


def field_scores(tags,arm,pred,y,c,lead_offset=0):
    if pred.shape[2]>4:
        scores = rows(tags,arm,pred,y,c)
    else:
        error = y-pred
        inc = pred-c
        avg = error.mean(2,keepdim=True)
        gap = error.diff(dim=2)
        batch_mean = lambda z:z.square().flatten(1).mean(1)
        a = torch.stack((batch_mean(error-avg),batch_mean(avg),batch_mean(gap),
                         batch_mean(inc),(inc*(y-c)).flatten(1).mean(1)),dim=-1)
        values = torch.cat((a,error.square().mean((1,3,4))),dim=-1).tolist()
        scores=[]
        for info,v in zip(tags,values):
            rec = dict(info,arm=arm,**dict(zip(("dynamic","mean_field","lag1","energy","dot"),v[:5])))
            scores.extend(dict(rec,lead=i,mse=m) for i,m in enumerate(v[5:],1))
    if lead_offset:
        for row in scores:
            row["lead"]+=lead_offset
    return scores


@torch.inference_mode()
def evaluate(index,pool,coefs,helper):
    batches = {(k,m):[] for k in HEADS for m in MODES}
    audits = []
    for s in slices(len(index),batch=10):
        labels = index.iloc[s].to_dict("records")
        for mode,z,driving,a,c,y in trials(pool,s,helper,verify=s.start==0):
            previous = previous_errors(y-c)
            tags = [dict(info,anchor=mode) for info in labels]
            for kind in HEADS:
                suffix = slice(1,None) if kind=="teacher" else slice(None)
                c_,y_ = c[:,:,suffix],y[:,:,suffix]
                delta = 1 if kind=="teacher" else 0
                output = batches[kind,mode]
                output.extend(field_scores(tags,"fixed",c_,y_,c_,delta))
                if kind=="teacher":
                    p = c_+untile(previous[:,:,:,1:])
                    output.extend(field_scores(tags,"previous",p,y_,c_,delta))
                for arm in ARMS:
                    v = features(mode,kind,z,driving,a.get(arm),previous)
                    d = untile(v @ coefs[mode,kind,arm])
                    if kind=="free" and mode!="observed":
                        d = d-d.mean(2,keepdim=True)
                        assert d.mean(2).abs().max()<2e-6
                    assert d.isfinite().all()
                    output.extend(field_scores(tags,arm,c_+d,y_,c_,delta))
            if s.start==0:
                for k,v in a.items():
                    maximum = torch.linalg.matrix_norm(v,ord=2,dim=(-2,-1)).max().item()
                    assert maximum<LIMIT+1.e-5,(mode,k,maximum)
                    audits.append(dict(mode=mode,arm=k,maximum=maximum))
    return {k:pd.DataFrame(a) for k,a in batches.items()},audits


def independent_reports(raw,path):
    fields = [t for t in (*METRICS,"lag4") if t in raw]
    keys = ["role","domain","file","rate","stratum","arm"]
    v = raw.groupby(keys)[fields].mean().reset_index()
    v.to_csv(path/"files.csv",index=False)
    result=[]
    for (domain,stratum),rows in v.groupby(["domain","stratum"]):
        for arm in ARMS:
            for ref in sorted(set(rows.arm)-{arm}):
                for metric in fields:
                    if metric in ("dot","energy"):
                        continue
                    score=paired(rows[rows.arm.isin((arm,ref))],metric,"arm",arm,ref)
                    if score:
                        result.append(dict(domain=domain,stratum=stratum,arm=arm,reference=ref,metric=metric,**score))
    pd.DataFrame(result).to_csv(path/"paired.csv",index=False)
    v.groupby(["domain","stratum","arm","file"])[fields].mean().groupby(
        level=["domain","stratum","arm"]).mean().to_csv(path/"absolute.csv")


def main(output):
    device()
    native_defaults()
    helper = Support()
    old,i,original = load_pool(FIT)
    new,j,active = select("fit")
    assert (len(i),len(j))==(2199,90)
    fit_files = set(zip(i.domain,i.file))|set(zip(j.domain,j.file))
    coef,scaling,fit_windows,bounds = fit((old,new),(i,j),helper)
    del old,new
    out = dict(code=digest(Path(__file__)),transition_code=digest(HERE/"signed_transition.py"),
               coefficients={"/".join(k):v.tolist() for k,v in coef.items()},fit_windows=fit_windows,
               fixed_loss_units=scaling,fit_native_cache=original,activity_issue=active["cache_sha"],
               fit_operator_max=bounds,new_native_calls=0,confirmation_opened=0,teacher_uses_actual_previous=True,
               teacher_features_never_enter_free=True,panels={})
    output.mkdir(parents=True,exist_ok=True)
    (output/"fit_receipt.json").write_text(json.dumps(out,indent=2)+"\n")
    for panel in ("activity","canonical"):
        if panel == "activity":
            pool,index,rec = select("development")
            identity = rec["cache_sha"]
        else:
            pool,index,identity = load_pool(VALID)
            index["stratum"] = "canonical"
        assert len(index)==(42 if panel=="activity" else 372)
        assert fit_files.isdisjoint(zip(index.domain,index.file))
        tables,audit = evaluate(index,pool,coef,helper)
        out["panels"][panel]=dict(cache=identity,windows=len(index),operator_audit=audit)
        for (kind,mode),table in tables.items():
            n = 4 if mode=="observed" else 20
            assert len(table)==len(index)*(n*(1+len(ARMS)) if kind=="free" else (n-1)*(2+len(ARMS)))
            path = output/panel/kind/mode
            path.mkdir(parents=True,exist_ok=True)
            table.to_csv(path/"physical_leads.csv.gz",index=False)
            if kind=="free" and mode!="observed":
                report(table,path,panel,mode,arms=ARMS,labels=LABELS)
            else:
                independent_reports(table,path)
        print("Verified full and supplied-state diagnostics on",len(index),panel,"windows",flush=True)
    (output/"receipt.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=OUT)
    main(p.parse_args().output)
