"""Fit local-scale detail corrections and test their fixed numerical transfer."""

from pathlib import Path

import pandas as pd
import torch
from torch.nn import functional as F

from analyze_scale import spatial
from boundary_data import HALF,load_fold,ordered
from fit_dynamic import setup
from fit_phase import GZIP,save,trusted
from hidden_resolution import ResolutionReadout,block_mean,detailed,grow
from innovation_assay import long_rows,measures
from issue_boundary import prepare
from matched_training import fit_model,forecast
from score_innovation_assay import files
from score_phase_tangents import boot,gain
from stage_refinement_fields import filestamp
from train_fresh_state import CACHE


HERE=Path(__file__).resolve().parent
PREVIOUS=HERE.parent/"hidden_boundary_task"
OUT=HERE/"scale_fit"
MODES=("global","local_input","local_input_output","permuted_scale")


def observation_scale(x):
    texture=spatial(x)
    energy=texture.square().mean((1,2),keepdim=True)
    local=block_mean(energy).clamp_min(1e-12).sqrt()
    context=x.square().mean((1,2,3,4),keepdim=True).sqrt().clamp_min(.003)
    return local/context


@torch.no_grad()
def features(record,normal):
    q,a,s=detailed(record)
    x=record[0]["x"].cuda()
    ratio=(observation_scale(x)/normal).clamp(.25,4.)
    shift=ratio.roll((4,16),dims=(3,4))
    torch.testing.assert_close(ratio.square().sum((2,3,4)),shift.square().sum((2,3,4)),atol=5e-5,rtol=3e-6)
    base=q["aligned"]
    def join(r,change):
        fine=(base[:,34:].sinh()/r).asinh() if change else base[:,34:]
        return torch.cat((base[:,:34],fine,r.expand(-1,-1,20,-1,-1)),1)
    z={"global":join(torch.ones_like(ratio),False),"local":join(ratio,True),"shifted":join(shift,True)}
    return z,a,s


class LocalScaleReadout(ResolutionReadout):
    def forward(self,q,anchor,scale,mode):
        if mode in ("global","local_input"):
            return super().forward(q[:,:48],anchor,scale,"detail")
        first=self.spatial(q[:,:48])
        state=self.temporal(first)
        out=self.readout(torch.cat((first,state),1))
        wide=block_mean(out[:,:2])
        high=(out[:,2:]-block_mean(out[:,2:]))*q[:,48:49]
        return anchor+grow(wide+high,2)*scale,state


def evaluate(rows,point,y,reference,scope,fold,step):
    frame=pd.DataFrame(rows).assign(panel=scope)
    valid=torch.ones_like(y[:,:1])
    return [long_rows(frame,42,scope,k,measures(y,z,valid,reference,z-reference)).assign(checkpoint=step,fold=fold)
            for k,z in {"reference":reference,**point}.items()]


def numeric_packet(v,j):
    data=dict(observed=v["x"],native=v["b"],history=v["h"],hidden=v["direct"],
              rate=torch.tensor([q["rate"] for q in v["rows"]]))
    return prepare(data,HALF/str(j)/"auxiliary"/"outer")


def model_key(mode):
    if mode=="global":
        return "global"
    if mode=="permuted_scale":
        return "shifted"
    return "local"


def compare(data):
    f=data.assign(first=data.mse.where(data.lead.eq(1)),early5=data.mse.where(data.lead.le(5)),
                  late5=data.mse.where(data.lead.ge(16)))
    keys=["mse","first","early5","late5","dynamic","lag1","lag4","energy","alignment"]
    table=[]
    for (scope,step),v in f.groupby(["scope","checkpoint"]):
        scores=files(v,["arm"],keys)
        for metric in keys[:7]:
            x=scores[metric].unstack("arm")
            for a in MODES:
                for b in (*MODES,"reference"):
                    if a!=b:
                        table.append(dict(scope=scope,checkpoint=step,metric=metric,arm=a,reference=b,**boot(x[[a,b]],gain)))
    return pd.DataFrame(table)


def run():
    setup()
    torch.set_num_threads(4)
    root=PREVIOUS/"numerical_transfer"
    numeric=trusted(root,"registration.csv")
    issued_cache=CACHE/numeric["packet_file"]
    labels=CACHE/numeric["targets_file"]
    assert filestamp(issued_cache)==numeric["packet_sha256"] and filestamp(labels)==numeric["targets_sha256"]
    source=torch.load(issued_cache,map_location="cpu",weights_only=True)
    patches=[]
    for j in (0,1,2):
        batch,receipt=load_fold(j)
        exposed,truth,_=batch["fitting"]
        measured,actual,_=batch["held"]
        normal=float(observation_scale(exposed["x"].cuda()).median())
        assert .05<normal<.8
        training=features(batch["fitting"],normal)
        held=features(batch["held"],normal)
        ledger=ordered(exposed,truth,j,42)
        path=OUT/str(j)
        fit={}
        for k in MODES:
            fit[k],_=fit_model(LocalScaleReadout,k,model_key(k),training,held,truth.cuda(),ledger,path/k,42)
        assembled={}
        for label,ref in source.items():
            fold,scope=label.split("/")
            if int(fold)!=j:
                continue
            q=features(numeric_packet(ref,j),normal)
            modes={k:{} for k in (128,384)}
            for k in MODES:
                net=LocalScaleReadout().cuda().eval()
                for step in (128,384):
                    weight=path/k/f"step{step}.pt"
                    trusted(weight.parent,weight.name)
                    net.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True))
                    modes[step][k]=forecast(net,q,k,model_key(k))
            assembled[label]=modes
        cache=CACHE/f"boundary-local-scale-numerical-issue-{j}.pt"
        torch.save(assembled,cache)
        label_set=torch.load(labels,map_location="cpu",weights_only=True)
        for step in (128,384):
            measured_p={k:v[step] for k,v in fit.items()}
            patches.extend(evaluate(measured["rows"],measured_p,actual,measured["hidden"],"measured_original",j,step))
            for label,result in assembled.items():
                n=source[label]
                patches.extend(evaluate(n["rows"],result[step],label_set[label],n["direct"],label.split("/")[1],j,step))
        pd.DataFrame(ledger).to_csv(path/"draws.csv",index=False,header=False)
        save(path,fold=j,normal=normal,source=receipt["reference_binding"],numerical_issued_cache=cache.name,
             numerical_forecast_hash=filestamp(cache),numerical_issued_before_scoring=True)
        print("Local texture scale correction",j,normal,flush=True)
    raw=pd.concat(patches,ignore_index=True)
    raw.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    scores=compare(raw)
    scores.to_csv(OUT/"paired.csv",index=False)
    save(OUT,code=filestamp(__file__),protocol=filestamp(HERE/"PROTOCOL.md"),old_issue=numeric["packet_sha256"],
         models=3*len(MODES),updates=3*len(MODES)*384,new_native_denoises=0,new_confirmation_opened=0)
    print(scores.query('checkpoint==384 and metric=="mse" and reference in ["reference","global","permuted_scale"]')
          [["scope","arm","reference","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)


if __name__=="__main__":
    run()
