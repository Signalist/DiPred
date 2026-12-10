"""Recompute physical losses, validate weights, and aggregate the matched seeds."""

import json
from pathlib import Path
import struct

import numpy as np
import pandas as pd

from analyze_alignment import paired
from fit_material import LABELS, METRICS, REFERENCES, render
from kinematics_data import digest
from material import ARMS, HERE, Innovation

KEYS=["panel","checkpoint","domain","stratum","role","rate","file","arm"]
SEEDS=(42,7,109)
COMPARE=("mse","dynamic","mean_field","lag1","lag4","first","early5","late5","fluctuation")


def image_shape(path):
    with path.open("rb") as f:
        return struct.unpack(">II",f.read(24)[16:24])


def check(root,script,steps):
    manifest=json.loads((root/"receipt.json").read_text())
    assert manifest["code"]==digest(script)
    assert manifest["model"]==digest(HERE/"material.py")
    assert manifest["confirmation_files_opened"]==0 and manifest["fit_native_calls"]==0
    assert manifest["checkpoints"]==list(steps)
    training=manifest["training"]
    assert set(training)==set(ARMS)
    count=sum(v.numel() for v in Innovation().parameters())
    assert {training[k]["parameters"] for k in ARMS}=={count}
    assert len({v["identical_blocks_sha"] for v in training.values()})==1
    for name,state in training.items():
        assert state["updates"]==steps[-1] and list(map(int,state["weights"]))==list(steps)
        for limit,h in state["weights"].items():
            assert digest(root/f"{name}_{limit}.pt")==h
        log=pd.read_csv(root/f"{name}_training.csv")
        assert len(log)==steps[-1] and log.correction_energy.iloc[0]==0
        assert log.step_gradient.iloc[2]>0 and log.state_variance.gt(0).all()
        assert np.isfinite(log.select_dtypes("number")).all().all()
    raw=pd.read_csv(root/"physical_leads.csv.gz",low_memory=False)
    assert len(raw)==len(steps)*414*20*(len(ARMS)+len(REFERENCES))==manifest["physical_records"]
    assert set(raw.arm)==set(ARMS+REFERENCES)
    assert np.isfinite(raw[["mse","dynamic","mean_field","lag1","lag4","dot","energy"]]).all().all()
    idx=["panel","checkpoint","domain","stratum","role","rate","file","member","origin","arm"]
    coverage=raw.groupby(idx).lead.agg(["min","max","nunique"])
    assert (coverage.to_numpy()==[1,20,20]).all()
    err=raw.groupby(idx).mse.mean()
    split=(raw.assign(sum_mse=raw.dynamic+raw.mean_field).groupby(idx).sum_mse.first())
    assert np.allclose(err,split,atol=2e-10,rtol=3e-6)
    file=pd.read_csv(root/"files.csv.gz")
    recomputed=err.rename("mse").reset_index().groupby(KEYS).mse.mean().sort_index()
    saved=file.set_index(KEYS).mse.sort_index()
    assert saved.index.equals(recomputed.index)
    assert np.allclose(recomputed,saved,atol=2e-10,rtol=2e-6)
    for path in root.glob("*.png"):
        width,height=image_shape(path)
        assert 2*width==5*height
    assert len(list(root.glob("*.png")))==22
    return file.assign(seed=manifest["seed"]),len(raw)


def sumrep(tables,root):
    same=pd.concat(tables,ignore_index=True)
    assert same.groupby(KEYS).seed.nunique().eq(len(SEEDS)).all()
    outputs=[]
    combined=same.groupby(KEYS)[list(METRICS)].mean().reset_index()
    combined.to_csv(root/"files_after_seed_mean.csv.gz",index=False)
    same.to_csv(root/"files_each_seed.csv.gz",index=False)
    for kind,table in [("after_seed_mean",combined),*((seed,same[same.seed.eq(seed)]) for seed in SEEDS)]:
        for key,q in table.groupby(KEYS[:4]):
            for ref in sorted(set(q.arm)-{"native_material"}):
                sel=q[q.arm.isin(("native_material",ref))]
                pivot=sel.groupby(["file","rate","arm"]).mse.mean().unstack("arm").groupby(level="file").mean()
                ratio=100*(1-pivot.native_material/pivot[ref])
                for metric in COMPARE:
                    score=paired(sel,metric,"arm","native_material",ref)
                    if score:
                        outputs.append(dict(zip(KEYS[:4],key),seed=kind,reference=ref,metric=metric,
                                           positive_files=int(ratio.gt(0).sum()),median_file_gain=float(ratio.median()),
                                           **score))
    pd.DataFrame(outputs).to_csv(root/"paired_seed_sensitivity.csv",index=False)
    curves=pd.concat([pd.read_csv(root/str(s)/"curves.csv") for s in SEEDS],ignore_index=True)
    by=curves.groupby([*KEYS[:4],"arm","lead"]).mse.mean().reset_index()
    by.to_csv(root/"curves_seed_mean.csv",index=False)
    for (panel,_,domain,stratum),g in by.groupby(KEYS[:4]):
        pivot=g.pivot(index="lead",columns="arm",values="mse")
        names=("native","simple_refit","prior_final","strong_state_history","native_material","native_parallel",
               "native_fixed","history_material")
        render(pivot,{a:LABELS[a] for a in names},root/f"{panel}_{domain}_{stratum}_mean")


def check_online_and_diag(root):
    rec=json.loads((root/"online.json").read_text())
    online=pd.read_csv(root/"online.csv")
    assert rec["number_of_windows"]==24 and online.windows.sum()==24
    assert online.loc[online.arm.eq("history_standalone"),"native_calls_each"].eq(0).all()
    assert online.loc[~online.arm.eq("history_standalone"),"native_calls_each"].eq(4).all()
    assert online.mse_drift.max()<.001
    trace=pd.read_csv(root/"material_windows.csv.gz",low_memory=False)
    assert len(trace)==414*9*5 and trace.part.nunique()==5
    assert np.allclose(trace.fixed_mse-trace.mse,2*trace["dot"]-trace.energy,rtol=2e-5,atol=3e-10)
    overview=json.loads((root/"material_receipt.json").read_text())
    assert overview["raw_records"]==len(trace) and overview["added_native_calls"]==0


def main():
    stage=HERE/"screen"/"42"
    rep=HERE/"replication"
    _,screen=check(stage,HERE/"fit_material.py",(120,360))
    check_online_and_diag(stage)
    entries=[check(rep/str(s),HERE/"replicate.py",(360,720)) for s in SEEDS]
    assert all(df.seed.unique().tolist()==[s] for s,(df,_) in zip(SEEDS,entries))
    sumrep([df for df,_ in entries],rep)
    ctrl=json.loads((HERE/"motion_control"/"receipt.json").read_text())
    assert ctrl["rows"]==414*20*2 and ctrl["only_hidden_displacement_flipped"]
    for step,sha in ctrl["weights"].items():
        assert digest(HERE/"motion_control"/f"opposite_motion_{step}.pt")==sha
    print("Verified",screen+sum(n for _,n in entries),"genuine full-horizon lead records,",
          len(SEEDS),"matched replicate seeds and the separate one-trajectory audit.",flush=True)


if __name__=="__main__":
    main()
