"""Test a genuinely zero-Native residual model and the matched one-trajectory alternative."""
import argparse

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from matched_modality import paths as measured_paths
from ridge_data import FOLDS, ROOT, features, fold_arrays, identity, load
from run_innovations import read_json
from sampling_context.score_context import boot, gain
from score_external import METRICS, GZIP
from score_innovations import shared_clock
from score_ridge import measure
from train_ridge import ARMS, RUNS, SEEDS, STEPS, Residual, fit_model, schedule, inputs

OUT = ROOT/"history"
INTERVENTION = ROOT/"history_identity.json"
COMPARE = (
    ("history_with_native","history_without_native"),
    ("history_without_native","ordinary_ridge"),
    ("history_without_native","strong_state_history"),
    ("measured_with_native","history_without_native"),
    ("measured_without_native","history_without_native"),
    ("history_with_native","measured_with_native"),
)


def panel():
    p = load()["measured"]
    observed,_ = measured_paths()
    pack = torch.load(observed,map_location="cpu",weights_only=False)
    ordered = sorted(range(len(pack["rows"])), key=lambda i:identity(pack["rows"][i]))
    assert list(map(identity,p.rows)) == [identity(pack["rows"][i]) for i in ordered]
    center = p.issued["strong_state_history"]
    strict = p.issued["strict_full"]
    native = p.issued["native"]
    rates = torch.tensor([row["rate"] for row in p.rows])
    p.features = features(pack["x"][ordered],center,strict,native,rates)
    p.center = center
    # Source labels are bound by the common data manifest, and hidden from both inputs.
    write(INTERVENTION,dict(byte_identity=sha_file(ROOT/"data_identity.json"),data_code=sha_file(ROOT/"ridge_data.py"),
                            shared_train=sha_file(ROOT/"train_ridge.py"),script=sha_file(__file__),
                            baselines=["strong_state_history","strict_full"],windows=len(p.rows),
                            native_calls_at_inference={"with_native":4,"without_native":0}))
    return p.to("cuda")


def run():
    torch.set_num_threads(4)
    p=panel()
    for seed in SEEDS:
        for fold,groups in enumerate(FOLDS):
            fit,_=fold_arrays(p.rows,groups)
            order=schedule(fit,seed)
            assert order==read_json(RUNS/f"schedule_{seed}_{fold}.json")
            for arm in ARMS:
                path=RUNS/f"history_anchor_{arm}_{seed}_{fold}"/"receipt.json"
                if not path.exists():
                    fit_model(p,order,"history_anchor",arm,seed,fold)
                print(seed,fold,arm,flush=True)


def predict(model,p,ids,arm):
    model=model.cuda().eval()
    y=model(inputs(p.features[ids],arm))
    return p.center[ids]+y


def summary(frame):
    result=[]
    paired=shared_clock(frame)
    for regime,p,metrics in (("all_20",frame,METRICS),("same_10_targets",paired,("mse",))):
        for step,q in p.groupby("checkpoint"):
            for rate in (0,1,2):
                s=q if rate==0 else q[q.rate.eq(rate)]
                for seed,w in [(0,s),*s.groupby("seed")]:
                    for metric in metrics:
                        wide=w.groupby(["group","file","arm"])[metric].mean().unstack("arm")
                        for a,b in COMPARE:
                            table=wide[[a,b]]
                            assert len(table)==16
                            result.append(dict(regime=regime,checkpoint=step,rate=rate,seed=seed,metric=metric,arm=a,
                                               reference=b,files_improved=int(table[a].lt(table[b]).sum()),
                                               **boot(table,gain)))
    return pd.DataFrame(result)


@torch.no_grad()
def score():
    torch.set_num_threads(4)
    p=panel()
    leads=[]
    for seed in SEEDS:
        for fold,groups in enumerate(FOLDS):
            _,held=fold_arrays(p.rows,groups)
            for step in STEPS:
                for arm in ARMS:
                    path=RUNS/f"history_anchor_{arm}_{seed}_{fold}"
                    proof=read_json(path/"receipt.json")
                    assert proof["data"]==sha_file(ROOT/"data_identity.json")
                    weight=path/f"step{step}.pt"
                    assert proof["products"][weight.name]==sha_file(weight)
                    m=Residual()
                    m.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True))
                    corrected=predict(m,p,held,arm)
                    leads+=measure(p,f"history_{arm}",seed,fold,"measured","measured",step,held,corrected)
    fresh=pd.DataFrame(leads)
    pre=ROOT/"scores"/"physical_leads.csv.gz"
    prev=read_json(ROOT/"scores"/"receipt.json")
    assert prev["products"][pre.name]==sha_file(pre)
    prev_data=pd.read_csv(pre,low_memory=False)
    prev_data=prev_data.loc[prev_data.domain.eq("measured") & prev_data.arm.isin(
        {x for ab in COMPARE for x in ab if not x.startswith("history_")}
    )]
    all_rows=pd.concat([fresh,prev_data],ignore_index=True)
    key=["file","boundary","rate","seed","checkpoint","arm"]
    assert not all_rows.duplicated([*key,"lead"]).any()
    assert all_rows.groupby(["seed","checkpoint","arm"]).size().eq(64*20).all()
    all_rows=all_rows.assign(first=all_rows.mse.where(all_rows.lead.eq(1)),
                             early5=all_rows.mse.where(all_rows.lead.le(5)),
                             late5=all_rows.mse.where(all_rows.lead.ge(16)))
    OUT.mkdir(exist_ok=True)
    fresh.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    res=summary(all_rows)
    res.to_csv(OUT/"paired.csv",index=False)
    q=res[(res.seed==0)&(res.metric=="mse")&(res.rate==0)&(res.checkpoint==320)]
    print(q[["regime","arm","reference","effect_pct","file_lo","file_hi"]].to_string(index=False))
    write(OUT/"receipt.json",dict(code=sha_file(__file__),identity=sha_file(INTERVENTION),matched=sha_file(pre),
                                 products={n.name:sha_file(n) for n in OUT.iterdir() if n.name!="receipt.json"}))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("train","score"))
    (run if p.parse_args().action=="train" else score)()
