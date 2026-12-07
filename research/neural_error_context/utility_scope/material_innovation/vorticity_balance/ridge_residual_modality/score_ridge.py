"""Score only folds excluded from the corresponding additional training."""
import argparse

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from analyze_alignment import render
from ridge_data import DOMAINS, FOLDS, ROOT, fold_arrays, load
from run_innovations import read_json
from sampling_context.score_context import boot, gain
from score_external import GZIP, METRICS, measurements
from score_innovations import shared_clock
from train_ridge import ARMS, RUNS, SEEDS, STEPS, Residual, inputs

CENTER = "ordinary_ridge"
MODEL = "measured_with_native"
OTHERS = ("measured_without_native","numerical_with_native","numerical_without_native")
SCALES = ("scale_fit_blend","scale_full")
BASELINES = (CENTER,"native","ordinary_logit","strong_state_history","simple_refit","strong_direct","prior_final","fforma6","empirical","full","fit_blend")
PAIRS = [(MODEL,b) for b in (*OTHERS,*BASELINES,*SCALES)]+[(a,CENTER) for a in (*OTHERS,*SCALES)]


def measure(p, arm, seed, fold, domain, training, step, index, prediction):
    r = [dict(p.rows[i],case=str(p.rows[i]["group"]),actual_dt_s=p.rows[i]["dt"],
              source_equivalent_dt_s=p.rows[i]["dt"]) for i in index]
    y = p.target[index].cpu()
    out = prediction.cpu()
    full = torch.ones((len(y),20,32,64),dtype=torch.bool)
    leads = measurements(r,arm,seed,out,y,full)
    e, d = (y-p.center[index].cpu()).double(), (out-p.center[index].cpu()).double()
    ed, dd = e-e.mean(2,keepdim=True), d-d.mean(2,keepdim=True)
    axes = (1,2,3,4)
    utility = [(2*(e*d).mean(axes), d.square().mean(axes)),(2*(ed*dd).mean(axes),dd.square().mean(axes))]
    values = torch.stack([x for pair in utility for x in pair],dim=1).tolist()
    for i, row in enumerate(r):
        v = values[i]
        for offset in range(20):
            leads[i*20+offset].update(rate=row["rate"],boundary=row["boundary"],fold=fold,domain=domain,
                 training=training,checkpoint=step,dot2=v[0],energy=v[1],dynamic_dot2=v[2],dynamic_energy=v[3])
    return leads


def scalar(train, test, fit, held, arm):
    reference = train.center
    direction = train.issued[arm]-reference
    residual = train.target-reference
    target = test.center[held].clone()
    coefficients = {}
    for rate in (1,2):
        ids = [i for i in fit if int(train.rows[i]["rate"]) == rate]
        ix = [j for j,k in enumerate(held) if int(test.rows[k]["rate"])==rate]
        d = direction[ids]
        energy = d.square().mean().clamp_min(1e-20)
        coef = (d.mul(residual[ids]).mean()/energy).clamp(0,1)
        target[ix] += coef*(test.issued[arm][held][ix]-test.center[held][ix])
        coefficients[str(rate)] = coef.item()
    return target, coefficients


@torch.no_grad()
def score_folds(panels,seeds):
    leads, recorded = [], []
    for seed in seeds:
        for fold, groups in enumerate(FOLDS):
            fit, held = fold_arrays(panels["measured"].rows,groups)
            for step in STEPS:
                instantiated = {}
                for source in DOMAINS:
                    for arm in ARMS:
                        path = RUNS/f"{source}_{arm}_{seed}_{fold}"
                        receipt = read_json(path/"receipt.json")
                        weight = path/f"step{step}.pt"
                        assert receipt["products"][weight.name] == sha_file(weight)
                        assert receipt["data"] == sha_file(ROOT/"data_identity.json")
                        assert receipt["train_code"] == sha_file(ROOT/"train_ridge.py")
                        net = Residual().cuda().eval()
                        net.load_state_dict(torch.load(weight,map_location="cuda",weights_only=True))
                        instantiated[source,arm] = net
                for domain,p in panels.items():
                    for (source,arm),net in instantiated.items():
                        corrected = p.center[held]+net(inputs(p.features[held],arm))
                        leads += measure(p,f"{source}_{arm}",seed,fold,domain,source,step,held,corrected)
                    for baseline in BASELINES:
                        leads += measure(p,baseline,seed,fold,domain,"frozen",step,held,p.issued[baseline][held])
                    for dir_arm in ("fit_blend","full"):
                        calibrated,c = scalar(panels[domain],p,fit,held,dir_arm)
                        leads += measure(p,f"scale_{dir_arm}",seed,fold,domain,domain,step,held,calibrated)
                        if step == STEPS[-1] and seed==seeds[0]:
                            recorded.append(dict(domain=domain,fold=fold,arm=dir_arm,coefficient=c))
    frame = pd.DataFrame(leads)
    return frame,recorded


def paired(lead):
    result=[]
    same = shared_clock(lead)
    for regime,p,metrics in (("all_20",lead,METRICS),("same_10_targets",same,("mse",))):
        for (domain,step),q in p.groupby(["domain","checkpoint"]):
            for rate in (0,1,2):
                s=q if rate==0 else q[q.rate.eq(rate)]
                for seed,w in [(0,s),*s.groupby("seed")]:
                    for metric in metrics:
                        wide=w.groupby(["group","file","arm"])[metric].mean().unstack("arm")
                        for a,b in PAIRS:
                            table=wide[[a,b]]
                            assert len(table)==16
                            paired=boot(table,gain)
                            result.append(dict(domain=domain,checkpoint=step,regime=regime,rate=rate,
                                               seed=seed,metric=metric,arm=a,reference=b,
                                               files_improved=int(table[a].lt(table[b]).sum()), **paired))
    return pd.DataFrame(result)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--seed",action="append",type=int,choices=SEEDS)
    seeds=p.parse_args().seed or SEEDS
    torch.set_num_threads(4)
    panel={k:v.to("cuda") for k,v in load().items()}
    out=ROOT/("pilot_score" if len(seeds)<3 else "scores")
    out.mkdir(exist_ok=True)
    frame, scales=score_folds(panel,seeds)
    key=["domain","file","boundary","rate","seed","checkpoint","arm"]
    assert not frame.duplicated([*key,"lead"]).any()
    assert frame.groupby(key).lead.nunique().eq(20).all()
    assert frame.groupby(["domain","seed","checkpoint","arm"]).size().eq(64*20).all()
    frame=frame.assign(first=frame.mse.where(frame.lead.eq(1)),early5=frame.mse.where(frame.lead.le(5)),
                       late5=frame.mse.where(frame.lead.ge(16)))
    frame.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    frame.groupby(["domain","group","file","rate","checkpoint","seed","arm"])[
        [*METRICS,"dot2","energy","dynamic_dot2","dynamic_energy"]
    ].mean().reset_index().to_csv(out/"files.csv",index=False)
    tables=paired(frame)
    tables.to_csv(out/"paired.csv",index=False)
    write(out/"scalar_fit.json",scales)
    latest=frame[frame.checkpoint.eq(STEPS[-1])]
    mean=latest.groupby(["domain","file","rate","arm","lead"]).mse.mean().groupby(
        level=["domain","rate","arm","lead"]).mean().reset_index()
    mean.to_csv(out/"curves.csv",index=False)
    if len(seeds)==3:
        for (domain,rate),rows in mean.groupby(["domain","rate"]):
            curve=rows.pivot(index="lead",columns="arm",values="mse")
            render(curve,dict(native="Native DiPred",simple_refit="SimpleRes",ordinary_ridge="Frozen ridge",
                measured_with_native="Measured residual",numerical_with_native="Numerical residual",
                measured_without_native="Measured without Native increment"),out/f"{domain}_rate{rate}")
    r = tables[(tables.domain=="measured")&(tables.checkpoint==320)&(tables.regime=="all_20")&
               (tables.seed==0)&(tables.rate==0)&(tables.metric=="mse")&(tables.arm==MODEL)]
    print(r[["reference","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)
    write(out/"receipt.json", dict(code=sha_file(__file__), train=sha_file(ROOT/"train_ridge.py"),
         data=sha_file(ROOT/"data_identity.json"), seeds=list(seeds), archive_status="development_only",
         rows=len(frame), products={p.name:sha_file(p) for p in out.iterdir() if p.name!="receipt.json"}))


if __name__=="__main__":
    main()
