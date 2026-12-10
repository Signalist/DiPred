"""Replay the mixed readers on the separate already scored source-held numerical file set."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
import pandas as pd
import torch

from differential_data import Support
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from innovation_assay import long_rows, measures
from innovation_packets import numeric_inputs, numeric_targets
from score_innovation_assay import files, shared_clock
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp

from coverage_data import archive, frame_hash
from field_data import numerical_source
from run_tendency import COVERAGE, MeanTendency, OUT as TENDENCY
from spatial_model import SpatialCorrector
from train_full_field import OUT as BASELINES, SEEDS, STEPS


HERE=Path(__file__).resolve().parent
OUT=HERE/"results"
REF="frozen_spatial"
NEW={"mixed_direct":SpatialCorrector,"mixed_mean":MeanTendency}


def points(seed,g,mode):
    if mode=="mixed_direct":
        head=(COVERAGE/str(g)/"mixed_w16" if seed==42 else COVERAGE/"replication"/str(seed)/str(g)/"mixed_w16")
    else:
        head=(TENDENCY/str(g)/"mean_tendency" if seed==42 else TENDENCY/"replication"/str(seed)/str(g)/"mean_tendency")
    return head


def validate_source(meta):
    om,raw,_=archive("fit")
    hm,held_raw,_=archive("source_held")
    current,table,_=numeric_inputs()
    y,_=numeric_targets()
    frames=frame_hash(held_raw["x"],held_raw["y"])
    older=frame_hash(raw["x"],raw["y"])
    now=frame_hash(current["x"],y["y"])
    assert hm[["file","origin","rate","group","boundary"]].equals(meta[["file","origin","rate","group","boundary"]])
    result={}
    for g,q in meta.groupby("group"):
        job=COVERAGE/str(int(g))
        trusted(job,"training_rows.csv")
        train=pd.read_csv(job/"training_rows.csv")
        hold=set.union(*(set(frames[j]) for j in q.index))
        assert not set(train.file)&set(q.file) and g not in set(train.group)
        files_old=set(om.file.iloc[train[train.pool.eq("old")].source_row])
        files_now=set(table.file.iloc[train[train.pool.eq("current")].source_row])
        assert files_old|files_now==set(train.file)
        overlap=0
        for _,row in train.iterrows():
            h=older[row.source_row] if row.pool=="old" else now[row.source_row]
            overlap += len(h&hold)
        assert overlap==0
        result[str(int(g))]=dict(training_files=train.file.nunique(),held_files=q.file.nunique(),
                                identical_held_training_frames=overlap)
    return result


@torch.no_grad()
def replay(p):
    result=[]
    used={}
    y=p["truth"].cpu()
    b=p["center"].cpu()
    m=p["meta"][["file","group","origin","rate","boundary"]]
    mask=torch.ones_like(y[:,:1])
    for seed in SEEDS:
        for a,cls in NEW.items():
            member=cls().cuda()
            for step in STEPS:
                field=torch.empty_like(p["center"])
                for g,v in m.groupby("group"):
                    ix=v.index.to_numpy()
                    saved=points(seed,int(g),a)
                    trusted(saved,f"step{step}.pt")
                    head=saved/f"step{step}.pt"
                    used[f"{seed}/{g}/{a}/{step}"]=filestamp(head)
                    member.load_state_dict(torch.load(head,map_location="cpu",weights_only=True))
                    d,_=member(p["query"]["empty_recurrent"][ix],p["scale"][ix],True)
                    field[ix]=d+p["center"][ix]
                z=field.cpu()
                result.append(long_rows(m,seed,"source_held_transfer",a,measures(y,z,mask,b,z-b)).assign(checkpoint=step))
    return pd.concat(result,ignore_index=True),used


def evaluate(f):
    out=[]
    p=f.assign(first=f.mse.where(f.lead.eq(1)),early5=f.mse.where(f.lead.le(5)),late5=f.mse.where(f.lead.ge(16)))
    for step,k in p.groupby("checkpoint"):
        plans=[("full",k),*((f"rate{r}",v) for r,v in k.groupby("rate")),
               *((f"matched{r}",v) for r,v in shared_clock(k).groupby("rate"))]
        for scope,q in plans:
            metrics=("mse",) if scope.startswith("matched") else ("mse","first","early5","late5","dynamic","lag1","lag4")
            for seed,r in ((0,q),*q.groupby("seed")):
                t=files(r,["arm"],metrics)
                for n in metrics:
                    z=t[n].unstack("arm")
                    for a,b in (("mixed_direct",REF),("mixed_mean",REF),("mixed_mean","mixed_direct"),
                                ("mixed_direct","empty_recurrent"),("mixed_mean","empty_recurrent"),
                                ("empty_recurrent",REF)):
                        out.append(dict(checkpoint=step,clock=scope,seed=int(seed),metric=n,arm=a,reference=b,**boot(z[[a,b]],gain)))
    return pd.DataFrame(out)


def plot(v):
    out=OUT/"figures"
    out.mkdir(exist_ok=True)
    k=["checkpoint","rate","lead","arm"]
    q=files(v,k,("mse",)).groupby(level=k).mean().reset_index()
    natives=q[q.arm.eq("native")][k[:-1]+["mse"]].rename(columns={"mse":"native_mse"})
    q=q.merge(natives,on=k[:-1],validate="many_to_one")
    q["gain"]=100*(1-q.mse/q.native_mse)
    q.to_csv(out/"curves.csv",index=False)
    t={"native":("Native","#777777"),"simple_refit":("SimpleRes","#9e68aa"),
       REF:("Fixed spatial","#262626"),"empty_recurrent":("Earlier source-trained readout","#da8000"),
       "mixed_direct":("Mixed direct","#0075a7"),"mixed_mean":("Mixed mean tendency","#30946d")}
    for rate,p in q[q.checkpoint.eq(384)].groupby("rate"):
        for name,label in (("mse","Physical velocity MSE"),("gain","MSE reduction vs Native (%)")):
            fig,ax=plt.subplots(figsize=(10,4),constrained_layout=True)
            for key,(legend,color) in t.items():
                g=p[p.arm.eq(key)].sort_values("lead")
                assert g.lead.tolist()==list(range(1,21))
                ax.plot(g.lead,g[name],color=color,label=legend,lw=1.45,marker="o",ms=2)
            if name=="mse":
                ax.set_yscale("log")
            else:
                ax.axhline(0,color="#777777",lw=.5)
            ax.set(xlabel="Forecast frame",ylabel=label,xticks=[1,5,10,15,20],xlim=(.8,20.2))
            ax.grid(axis="y",alpha=.18)
            ax.legend(ncol=2,fontsize=8,frameon=False)
            path=out/f"rate{rate}_{name}.png"
            fig.savefig(path,dpi=150)
            plt.close(fig)
            with Image.open(path) as im:
                assert im.size==(1500,600)
    save(out,images=4,physical_leads=20,code=filestamp(__file__),new_native_denoises=0,new_confirmation_opened=0)


def run():
    setup()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    p=numerical_source("source_held",Support())
    identity=validate_source(p["meta"])
    z,w=replay(p)
    prior=[]
    for seed in SEEDS:
        folder=BASELINES/"scores"/str(seed)/"source_held"
        trusted(folder,"leads.csv.gz")
        q=pd.read_csv(folder/"leads.csv.gz")
        prior.append(q[q.arm.isin((REF,"empty_recurrent","native","simple_refit"))])
    raw=pd.concat((z,*prior),ignore_index=True)
    k=["file","group","rate","origin","boundary","seed","checkpoint","arm"]
    assert raw.groupby(k).lead.nunique().eq(20).all() and not raw.duplicated(k+["lead"]).any()
    base=raw[raw.arm.eq(REF)]
    np.testing.assert_allclose(base.mse,base.base,rtol=5e-6,atol=2e-9)
    OUT.mkdir(exist_ok=True)
    raw.to_csv(OUT/"leads.csv.gz",index=False,compression=GZIP)
    pairs=evaluate(raw)
    pairs.to_csv(OUT/"paired.csv",index=False)
    plot(raw)
    save(OUT,code=filestamp(__file__),protocol=filestamp(HERE/"PROTOCOL.md"),identity=identity,weights=w,
         actual_held_windows=len(p["truth"]),seeds=list(SEEDS),trained_updates=0,
         new_native_denoises=0,new_confirmation_opened=0)
    q=pairs.query('checkpoint==384 and seed==0 and clock=="full" and metric=="mse"')
    print(q[["arm","reference","effect_pct","reynolds_lo","reynolds_hi","candidate_mse","reference_mse"]].round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
