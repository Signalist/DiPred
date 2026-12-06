"""Change only the frozen add-back point of the matched material-state experiment."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired, render
from fit_material import banks, fixed_scales, inputs, LABELS, METRICS, model_from, output, set_device, train
from fit_modal import schedule
from kinematics_data import digest
from material import ANCHOR as ORIGINAL
from physical_metrics import rows
from score_directions import IDS

HERE = Path(__file__).resolve().parent
STRONG = "prior_final"
ARMS = ("native_material","native_parallel","native_fixed","history_material")
REF = ("native","simple_refit","prior_final","strong_state_history","ordinary_logit","empirical","fforma6")


def alias(pools):
    """Reuse the source-frozen training routine's point slot with the new physical anchor."""
    return [{**p, ORIGINAL: p[STRONG]} for p in pools]


@torch.inference_mode()
def grade(root, step, pools, indexes, training):
    models = {}
    for arm in ARMS:
        path = root/f"{arm}_{step}.pt"
        assert digest(path)==training[arm]["weights"][str(step)]
        models[arm]=model_from(path)
    evidence = []
    for pool,index in zip(pools,indexes):
        for start in range(0,len(index),16):
            number=np.arange(start,min(start+16,len(index)))
            tags=index.iloc[number].to_dict("records")
            y,centre=pool["y"][number],pool[STRONG][number]
            for reference in REF:
                evidence.extend(rows(tags,reference,pool[reference][number],y,centre))
            for arm,net in models.items():
                d,_,_=output(net,inputs(pool,number,arm),arm)
                evidence.extend(rows(tags,arm,centre+d,y,centre))
    return pd.DataFrame(evidence).assign(checkpoint=step)


def export(all_,root):
    all_.to_csv(root/"physical_leads.csv.gz",index=False)
    a=all_.assign(first=all_.mse.where(all_.lead.eq(1)),early5=all_.mse.where(all_.lead.le(5)),
                  late5=all_.mse.where(all_.lead.ge(16)))
    dims=["checkpoint","panel","domain","stratum","role","rate","file","arm"]
    cases=a.groupby([*dims,*[v for v in IDS if v not in dims]])[list(METRICS)].mean()
    files=cases.groupby(level=dims)[list(METRICS)].mean().reset_index()
    files.to_csv(root/"files.csv.gz",index=False)
    reports=[]
    for group,d in files.groupby(dims[:4]):
        for arm in ARMS:
            for reference in sorted(set(d.arm)-{arm}):
                for metric in ("mse","dynamic","lag1","lag4","first","early5","late5"):
                    p=paired(d[d.arm.isin((arm,reference))],metric,"arm",arm,reference)
                    if p:
                        reports.append(dict(zip(dims[:4],group),arm=arm,reference=reference,metric=metric,**p))
    pd.DataFrame(reports).to_csv(root/"paired.csv",index=False)
    files.groupby([*dims[:4],"file","arm"])[list(METRICS)].mean().groupby(
        level=[*dims[:4],"arm"]).mean().to_csv(root/"absolute.csv")
    curve=all_[all_.checkpoint.eq(720)].groupby(
        ["panel","domain","stratum","file","rate","arm","lead"]).mse.mean()
    curve=curve.groupby(level=["panel","domain","stratum","file","arm","lead"]).mean()
    curve=curve.groupby(level=["panel","domain","stratum","arm","lead"]).mean().reset_index()
    curve.to_csv(root/"curves.csv",index=False)
    for (panel,domain,stratum),d in curve.groupby(["panel","domain","stratum"]):
        u=d.pivot(index="lead",columns="arm",values="mse")
        render(u,{k:LABELS[k] for k in ("native","simple_refit","prior_final",*ARMS)},
               root / f"{panel}_{domain}_{stratum}")


def main():
    set_device()
    root=HERE/"screen42"
    root.mkdir(exist_ok=True)
    pools,index,source=banks()
    altered=alias(pools[:2])
    linked=HERE.parent/"replication"/"42"/"receipt.json"
    registration=json.loads(linked.read_text())
    scale=registration["fixed_training_mse_scale"]
    assert scale==fixed_scales(pools[0],index[0])
    divisors=[torch.tensor([scale[d] for d in item.domain],device="cuda") for item in index[:2]]
    draws=schedule(index[0],index[1],720,42)
    train_info = {}
    for arm in ARMS:
        stats=train(root,arm,altered,index[:2],divisors,draws,42,(360,720))
        assert stats["anchor"]==ORIGINAL
        stats["anchor"]=STRONG
        train_info[arm]=stats
    proof=dict(source=digest(Path(__file__)),training_source=digest(HERE.parent/"fit_material.py"),
               architecture_source=digest(HERE.parent/"material.py"),frozen_point=STRONG,
               upstream=source,training=train_info,fixed_training_mse_scale=scale,seed=42,
               identical_source_budget_receipt=digest(linked),
               new_native_calls=0,controlled_transfer_data_used=False,confirmation_files_opened=0)
    (root/"fit.json").write_text(json.dumps(proof,indent=2)+"\n")
    traces=pd.concat([grade(root,j,pools[2:],index[2:],train_info) for j in (360,720)],ignore_index=True)
    export(traces,root)
    proof.update(rows=len(traces),done=True)
    (root/"receipt.json").write_text(json.dumps(proof,indent=2)+"\n")
    print("Completed fixed strong-center check with matched readouts on prior development only.",flush=True)


if __name__=="__main__":
    main()
