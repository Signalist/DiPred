"""Report complete-window results, physical edges and training-gradient tradeoffs."""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from analyze_alignment import render
from audit_exact_originals import draws, interval
from causal_transport import OUT as CAUSAL
from fit_block_state import SEEDS
from fit_phase import GZIP, save, trusted
from kinematics_data import digest
from score_phase import pairs

from fit_lag_objective import ARMS, OUT as FIT
from fit_phase_order import HERE, METRICS

OUT = HERE/"lag_analysis"
LAG = HERE/"lag_score"
HISTORY = HERE.parent/"early_residual_transition"/"history_score"
DIRECT = "causal_direct"
REFS = ("native","simple_refit","strong_direct","strict_history","history_staged","signed_selector","early_axis_scalar")


def margins(folder):
    trusted(LAG,"files.csv.gz")
    trusted(HISTORY,"files.csv.gz")
    q=pd.read_csv(LAG/"files.csv.gz").query('checkpoint==480 and seed=="mean_seed" and domain!="source"')
    z=pd.read_csv(HISTORY/"files.csv.gz").query('checkpoint==480 and seed=="mean_seed" and domain!="source" and arm in @REFS')
    full=pd.concat((q,z),ignore_index=True)
    report=full.groupby(["domain","panel","arm"])[METRICS].mean()
    report.to_csv(folder/"absolute.csv")
    exact,rng,rows={},np.random.default_rng(733),[]
    for (d,p),t in full.groupby(["domain","panel"]):
        by=t.set_index(["arm","file"])
        a=by.xs(ARMS[0],level="arm")
        for name in (DIRECT,*REFS):
            b=by.xs(name,level="arm")
            assert a.index.equals(b.index)
            for col in METRICS[:-1]:
                s=pairs(a,b,col,rng)
                if s:
                    n=len(a)
                    if n not in exact:
                        exact[n]=draws(n)
                    lo,hi=interval(a[col].to_numpy(),b[col].to_numpy(),*exact[n])
                    s.update(group_lo=lo,group_hi=hi)
                    rows.append(dict(domain=d,panel=p,arm=ARMS[0],reference=name,metric=col,**s))
    pd.DataFrame(rows).to_csv(folder/"paired.csv",index=False)


def gradients(folder):
    raw=[]
    for seed in SEEDS:
        for name in ARMS:
            path=FIT/str(seed)/name
            trusted(path,"gradient_parts.csv")
            t=pd.read_csv(path/"gradient_parts.csv")
            raw.append(t.assign(seed=seed,arm=name))
    step=pd.concat(raw,ignore_index=True)
    step.to_csv(folder/"gradient_parts.csv",index=False)
    report=step[step.step.ge(30)].assign(opposed=lambda p:p.cosine.lt(0)).groupby(["arm","seed"])[["lag1_to_point","cosine","opposed"]].mean()
    report.to_csv(folder/"gradient_summary.csv")


def transition(folder):
    terms=[]
    for seed in SEEDS:
        for root,file in ((CAUSAL,"causal_direct_edges.csv.gz"),(FIT,"edges.csv.gz")):
            d=root/str(seed)
            trusted(d,file)
            z=pd.read_csv(d/file,low_memory=False).query('checkpoint==480')
            terms.append(z)
    all_frames=pd.concat(terms,ignore_index=True)
    ref=all_frames[all_frames.arm.eq(DIRECT)].assign(arm="early_axis_scalar",point=lambda b:b.incumbent)
    all_frames=pd.concat((all_frames,ref),ignore_index=True)
    axes=["domain","panel","arm","lead"]
    result=all_frames.groupby([*axes,"file"]).point.mean().reset_index()
    result.to_csv(folder/"physical_lag1.csv.gz",index=False,compression=GZIP)
    r=result.groupby(axes).point.mean().unstack("arm")
    diff=100*(1-r.div(r[DIRECT],axis=0))
    diff.to_csv(folder/"lag1_vs_ordered_mse.csv")


def curves(folder):
    trusted(LAG,"curves.csv")
    trusted(HISTORY,"curves.csv")
    q=pd.read_csv(LAG/"curves.csv").query('arm in ["ordered_lag1","reflected_lag1","causal_direct"]')
    r=pd.read_csv(HISTORY/"curves.csv").query('arm in ["native","simple_refit","history_staged","signed_selector","early_axis_scalar"]')
    keys=["domain","panel","arm","lead"]
    combined=pd.concat((q,r),ignore_index=True)
    combined.to_csv(folder/"curves.csv",index=False)
    assert not combined.duplicated(keys).any()
    names={ARMS[0]:"Ordered phase + lag1 training",ARMS[1]:"Reflected phase + lag1 training",
           DIRECT:"Ordered phase + MSE training","native":"Native DiPred","simple_refit":"SimpleRes",
           "history_staged":"History-only staged","signed_selector":"Frozen selector","early_axis_scalar":"Learned first + scalar"}
    for (d,p),z in combined.groupby(keys[:2]):
        if d=="source":
            continue
        y=z.pivot(index="lead",columns="arm",values="mse")
        assert y.index.to_list()==list(range(1,21))
        render(y,{a:b for a,b in names.items() if a in y},folder/f"{d}_{p}")
    for path in folder.glob("*.png"):
        assert Image.open(path).size==(1500,600)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    margins(OUT)
    gradients(OUT)
    transition(OUT)
    curves(OUT)
    save(OUT,code=digest(Path(__file__)),lag_score=digest(LAG/"receipt.json"),controls=digest(HISTORY/"receipt.json"),
         updates=0,new_native_denoises=0,new_confirmation_opened=0)
