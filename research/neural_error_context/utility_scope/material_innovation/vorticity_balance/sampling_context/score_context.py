"""Compare seed-matched 20-frame errors and sampling interactions by original file."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_alignment import render
from context_model import ARMS, CONTEXTS
from kinematics_data import digest
from sampling_context.train_context import HERE, ID, RESULT, SAVED, read_json, write

METRICS = ("mse","first","early5","late5","dynamic","mean_field","lag1","lag4")
FIELDS = ("fluctuation","target_fluctuation","fluct_corr","energy","dot","utility")
OLD = HERE.parent/"correction_confidence/results/physical_leads.csv.gz"
FACTORS = {
    1: {"density_short": ("dense_short","sparse_short"), "density_long": ("dense_long","sparse_long"),
        "span_dense": ("dense_long","dense_short"), "span_sparse": ("sparse_long","sparse_short")},
    2: {"span_common": ("sparse_long","sparse_short"), "span_full": ("full","sparse_long")},
}
LABELS = {"native":"Native DiPred","simple_refit":"SimpleRes","spatial_midpoint":"Frozen spatial midpoint",
          "prior_final":"Prior strong neural","frozen_calibrated":"Existing calibrated motion",
          "native_recurrent":"Recurrent Native query","native_parallel":"Parallel Native query",
          "history_recurrent":"Recurrent history query"}


def add_metrics(frame):
    return frame.assign(first=frame.mse.where(frame.lead.eq(1)),early5=frame.mse.where(frame.lead.le(5)),
                        late5=frame.mse.where(frame.lead.ge(16)),utility=2*frame["dot"]-frame.energy)


def load(paths):
    all_points = []
    frozen = pd.read_csv(OLD,low_memory=False).query('arm == "fit_clock" and checkpoint == 480')
    selected = ["panel","role","domain","file","origin","boundary","member","rate","lead"]
    for loc in paths:
        record = read_json(loc/"receipt.json")
        seed = list(record["arms"].values())[0]["seed"]
        assert record["frozen"]==digest(loc/"lock.json")
        assert record["references"]==digest(loc/"references.csv.gz")
        ref = pd.read_csv(loc/"references.csv.gz",low_memory=False)
        keys = ref.loc[ref.arm.eq("native"),selected+["group","dt"]]
        prior = keys.merge(frozen.loc[frozen.seed.eq(seed)],on=selected,how="left",validate="one_to_one")
        assert len(prior)==len(keys) and prior.mse.notna().all()
        ref = pd.concat([ref,prior.assign(arm="frozen_calibrated")],ignore_index=True)
        for step in SAVED:
            all_points.append(ref.assign(seed=seed,context="reference",checkpoint=step))
        for arm in ARMS:
            key = "physical_leads.csv.gz"
            path = loc/arm/key
            assert record["arms"][arm]["artifacts"][key]==digest(path)
            p = pd.read_csv(path,low_memory=False)
            all_points.append(p.assign(seed=seed))
    consolidated = pd.concat(all_points,ignore_index=True)
    keys = [*ID,"checkpoint","context","seed","arm"]
    assert not consolidated.duplicated([*keys,"lead"]).any()
    assert consolidated.groupby(keys).lead.nunique().eq(20).all()
    return add_metrics(consolidated)


def boot(table, statistic):
    table = table.dropna()
    values = table.to_numpy(dtype=np.float64)
    if not len(values):
        return {}
    rng = np.random.default_rng(378)
    reps = rng.integers(len(values),size=(3000,len(values)))
    draws = values[reps].mean(1)
    files = table.groupby(level="group").size()
    groups = table.groupby(level="group").sum().loc[files.index].to_numpy()
    chosen = rng.integers(len(groups),size=(3000,len(groups)))
    gdraws = groups[chosen].sum(1)/files.to_numpy()[chosen].sum(1)[:,None]
    center = statistic(values.mean(0))
    lo,hi = np.quantile(statistic(draws),[.025,.975])
    gl,gh = np.quantile(statistic(gdraws),[.025,.975])
    return dict(effect_pct=center,file_lo=lo,file_hi=hi,reynolds_lo=gl,reynolds_hi=gh,
                files=len(values),groups=len(groups),candidate_mse=values[:,0].mean(),
                reference_mse=values[:,1].mean())


def gain(v):
    return 100*(1-v[...,0]/v[...,1])


def interaction(v):
    return gain(v[...,:2])-gain(v[...,2:])


def effects(points, scope, metrics):
    result = []
    for (panel,step),part in points.groupby(["panel","checkpoint"]):
        for seed in (0, *sorted(part.seed.unique())):
            current = part if seed==0 else part.loc[part.seed.eq(seed)]
            for metric in metrics:
                f = current.groupby(["group","file","rate","context","arm"])[metric].mean().unstack(["rate","context","arm"])
                def add(name, rate, comparisons, op=gain):
                    stats = boot(f[list(comparisons)],op)
                    if stats:
                        result.append(dict(panel=panel,scope=scope,checkpoint=step,seed=seed,rate=rate,
                                           metric=metric,comparison=name,**stats))
                for rate, contexts in CONTEXTS.items():
                    for ctx in contexts:
                        rec = (rate,ctx,"native_recurrent")
                        for k in ("native_parallel","history_recurrent"):
                            add(f"{ctx}:native_recurrent/{k}",rate,(rec,(rate,ctx,k)))
                        for ref in ("native","simple_refit","prior_final","empirical","fforma6",
                                    "strong_state_history","spatial_midpoint","frozen_calibrated"):
                            add(f"{ctx}:native_recurrent/{ref}",rate,(rec,(rate,"reference",ref)))
                    for name,(a,b) in FACTORS[rate].items():
                        for arm in ARMS:
                            add(f"{name}:{arm}",rate,((rate,a,arm),(rate,b,arm)))
                        for contrast in ("native_parallel","history_recurrent"):
                            add(f"{name}:interaction/{contrast}",rate,
                                ((rate,a,"native_recurrent"),(rate,a,contrast),
                                 (rate,b,"native_recurrent"),(rate,b,contrast)),interaction)
                if scope=="common_clock":
                    for ctx in ("sparse_short","sparse_long","full"):
                        for rival in ("native_parallel","history_recurrent"):
                            add(f"{ctx}:rate1-rate2/{rival}",0,
                                ((1,ctx,"native_recurrent"),(1,ctx,rival),
                                 (2,ctx,"native_recurrent"),(2,ctx,rival)),interaction)
    return result


def score(paths, out):
    out.mkdir(parents=True,exist_ok=True)
    p = load(paths)
    key = ["panel","group","file","rate","context","arm","checkpoint","seed"]
    per_file = p.groupby(key)[list(METRICS+FIELDS)].mean().reset_index()
    per_file.to_csv(out/"files_by_seed.csv",index=False)
    common = p.loc[(p.rate.eq(1)&p.lead.mod(2).eq(0)) | (p.rate.eq(2)&p.lead.le(10))].copy()
    common["physical_lead"] = np.where(common.rate.eq(1),common.lead//2,common.lead)
    common.groupby([*key,"physical_lead"]).mse.mean().reset_index().to_csv(out/"common_clock.csv.gz",index=False,
                                                                          compression={"method":"gzip","mtime":0})
    all_results = effects(per_file,"whole",METRICS)
    all_results += effects(common,"common_clock",("mse",))
    pd.DataFrame(all_results).to_csv(out/"paired.csv",index=False)
    curves = p.groupby(["panel","file","rate","context","checkpoint","arm","lead"]).mse.mean()
    curves = curves.groupby(level=["panel","rate","context","checkpoint","arm","lead"]).mean().reset_index()
    curves.to_csv(out/"curves.csv",index=False)
    for (panel,rate),rows in curves.groupby(["panel","rate"]):
        rows=rows[rows.checkpoint.eq(SAVED[-1])]
        m=rows.loc[rows.context.isin(("full","reference"))].pivot(index="lead",columns="arm",values="mse")
        render(m,LABELS,out/f"{panel}_rate{rate}")
    products=("files_by_seed.csv","common_clock.csv.gz","paired.csv","curves.csv",
              *(q.name for q in sorted(out.glob("*.png"))))
    write(out/"receipt.json",dict(code=digest(Path(__file__)),runs={v.name:digest(v/"receipt.json") for v in paths},
          calibrated_reference_sha256=digest(OLD),native_denoises=0,independent_confirmation_opened=0,
          physical_leads=len(p),products={q:digest(out/q) for q in products}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("runs",nargs="+")
    a=p.parse_args()
    score([RESULT/v for v in a.runs],a.out)
