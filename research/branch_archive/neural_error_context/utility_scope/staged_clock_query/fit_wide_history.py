"""Train the established no-Native staged architecture on the same wide samples."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from audit_exact_originals import draws, interval
from audit_first_native import OUT as FIRST_NATIVE_TEST
from build_relative_source import OUT as FOLDED
from causal_transport import fit
from dense_hindcast import support_error
from direction_data import physical
from episode_data import Support
from fit_dynamic import setup
from fit_history_route import FIRST, build, observed_views
from fit_phase import GZIP, save, trusted
from fit_regime_coverage import load_source_model
from fit_shear_transfer import HISTORY, OUT as SCHEDULE, banks, features
from history_basis import XOnlyCenter
from kinematics_data import digest
from phase_corrector import predict
from prepare_initial_field import model_from, profile
from probe_observability import score
from replay_opened_geometries import verified
from score_phase import pairs

from fit_coverage import BASE, DIRECT, OUT as WIDE, SEED, SUBS, evaluate, new_source, union
from repeat_coverage import OUT as FITTED
from repeat_inputs import saved_schedule
from score_coverage import METRICS, references
from score_replication import GROUPS, SEEDS, file_metrics, final_mean, load

from fit_observed_query import ACTUAL, NATURAL, OUT as OBSERVED

HERE = Path(__file__).resolve().parent
OUT = HERE / "wide_history"
POINT = "wide_history_only"
HIST_BASE = "wide_history_first_scalar"
LEGAL = ("x", "error", "strict_history")
MEASUREMENTS = ("mse", "first", "early5", "late5", "dynamic", "mean_field", "lag1", "lag4")


@torch.inference_mode()
def observed_inputs(x,h,e):
    legal_history, errors = [], []
    for chunk in x.split(6):
        state = chunk.cuda()
        legal_history.append(physical(h(state)[0]).cpu())
        errors.append(support_error(state,e).cpu())
    return dict(x=x,strict_history=torch.cat(legal_history),error=torch.cat(errors))


@torch.inference_mode()
def pure_views(rows, supplied, folder):
    assert set(supplied)==set(LEGAL)
    pieces = []
    for group in np.array_split(np.arange(len(rows)),max(1,(len(rows)+63)//64)):
        fields = {k:v[group] for k,v in supplied.items()}
        summary, arm = features(HISTORY,fields,rows.iloc[group],"strict_history")
        head = load_source_model(folder/HISTORY,summary.shared.shape[1],480)
        history = predict(head,summary,arm).cpu()
        pieces.append(history)
    return observed_views(rows,supplied,torch.cat(pieces))


def already_calibrated(views, first_model, coefficients):
    estimate=score(first_model,views[-2],views[-1])
    return build(views,estimate,coefficients)


def assemble():
    _,src,f,held,_,scale,stamp=banks()
    trusted(FOLDED,"folds.csv.gz")
    metadata=pd.read_csv(FOLDED/"folds.csv.gz",low_memory=False)
    assert src.input_sha256.tolist()==metadata.input_sha256.tolist()
    assert src.target_sha256.tolist()==metadata.target_sha256.tolist()
    trusted(FIRST,"moments.csv.gz")
    moments=pd.read_csv(FIRST/"moments.csv.gz",low_memory=False)
    trusted(FIRST,"scalar_profile.csv")
    coefficient=pd.read_csv(FIRST/"scalar_profile.csv").coefficient.to_numpy()
    folded=metadata.fold.to_numpy()
    packets, order, used = [], [], {}
    for j in range(3):
        ids=np.flatnonzero(folded==j)
        r=src.iloc[ids]
        fields={k:f[k][ids] for k in LEGAL}
        views=pure_views(r,fields,FOLDED/str(j))
        first=FIRST/str(j)/"motion"
        first_head=model_from(first,views[-2].shape[1])
        fit_curve=profile(moments[moments.fold.ne(j)]).to_numpy()
        packets.append(already_calibrated(views,first_head,fit_curve))
        order.extend(ids.tolist())
        used[str(j)]=dict(history=digest(FOLDED/str(j)/HISTORY/"receipt.json"),first=digest(first/"receipt.json"))

    origin=packets[0]
    for v in packets[1:]:
        origin=union(origin,v)

    h, e = XOnlyCenter(), Support()
    assert h.issue.native is None
    trusted(SUBS,"substitutions.csv.gz")
    selected, raw = new_source(pd.read_csv(SUBS/"substitutions.csv.gz",low_memory=False))
    trusted(WIDE,"selected_source.csv")
    baseline=pd.read_csv(WIDE/"selected_source.csv")
    assert selected.input_sha256.tolist()==baseline.input_sha256.tolist()
    active=observed_inputs(raw["x"],h,e)
    dev_model=SCHEDULE/str(SEED)
    ex=pure_views(selected,active,dev_model)
    first_root=FIRST_NATIVE_TEST/str(SEED)/"history_only"
    full_first=model_from(first_root,ex[-2].shape[1])
    additional=already_calibrated(ex,full_first,coefficient)
    whole=union(origin,additional)
    table=pd.concat((metadata.iloc[order],selected),ignore_index=True)
    y=torch.cat((f["y"][order],raw["y"]),dim=0).cuda()
    w=torch.as_tensor(metadata.iloc[order].domain.map(scale).to_numpy(),dtype=y.dtype,device=y.device)
    w=torch.cat((w,y.new_tensor(baseline.slot_loss_scale.to_numpy())))
    assert len(table)==len(w)==len(y)
    deployment=[]
    for r,b in held:
        view=pure_views(r,{k:b[k] for k in LEGAL},dev_model)
        deployment.append((r,b,already_calibrated(view,full_first,coefficient)))
    old_rows, old_fields, removed, replay=verified()
    assert not removed
    old=[]
    for domain,r in old_rows.groupby("domain"):
        ix=r.index.to_numpy()
        x=observed_inputs(old_fields["x"][ix],h,e)
        r=r.assign(panel=domain,phase="opened_replication",role="development",stratum="opened",member=0)
        view=pure_views(r,x,dev_model)
        old.append((r,{"y":old_fields["y"][ix]},already_calibrated(view,full_first,coefficient)))
    return whole,y,w,table,deployment,old,dict(source=stamp,opened=replay,folds=used,
               released_first=digest(first_root/"receipt.json"),released_history=digest(dev_model/HISTORY/"receipt.json"),
               released_scalar=digest(FIRST/"receipt.json"),registered_source=digest(WIDE/"receipt.json"))


def fit_seed(seed, packet, y, w, table, held, opened, stamp):
    parent=WIDE if seed==SEED else FITTED/str(seed)
    # Parent seed 42 records an extra index; use the same keyed view with one index field.
    if seed==SEED:
        name="new_domain_schedule.csv.gz"
        trusted(parent,name)
        schedule=pd.read_csv(parent/name,low_memory=False)
        keys=["file","input_sha256","rate","origin","panel"]
        columns=schedule[keys]
        index=table.reset_index().set_index(keys)["index"]
        assert columns.notna().all().all() and index.index.is_unique
        draw=index.loc[pd.MultiIndex.from_frame(columns)].to_numpy().reshape(-1,8)
        schedule_sha=digest(parent/name)
    else:
        draw,schedule_sha=saved_schedule(parent,table)
    folder=OUT/str(seed)
    folder.mkdir(exist_ok=True)
    spec=folder/"definition.json"
    write(spec,dict(code=digest(Path(__file__)),protocol=digest(HERE/"WHOLE_HISTORY_PROTOCOL.md"),
                    inputs=list(LEGAL),data=stamp,wide_draw=schedule_sha,seed=seed,no_native_input=True))
    place=folder/"causal_direct"
    fit(place,packet,y,w,draw,DIRECT,seed,digest(spec))
    raw,edges=[],[]
    evaluate(POINT,packet,place,held,opened,seed,raw,edges)
    zero,z_edges=[],[]
    evaluate(BASE,packet,None,held,opened,seed,zero,z_edges)
    observed=pd.DataFrame(zero).assign(arm=HIST_BASE)
    pd.concat((pd.DataFrame(raw),observed),ignore_index=True).to_csv(folder/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.concat([*edges,*[r.assign(arm=HIST_BASE) for r in z_edges]],ignore_index=True).to_csv(
        folder/"edges.csv.gz",index=False,compression=GZIP)
    save(folder,definition=digest(spec),fit=digest(place/"receipt.json"),seed=seed,updates=len(draw),
         new_native_denoises=0,new_confirmation_opened=0)
    print(seed,"wide zero-Native history",len(draw),flush=True)


def compare(seeds):
    tab=[]
    for seed in seeds:
        prior=WIDE if seed==SEED else FITTED/str(seed)
        q=load(prior)
        tab.extend((q[q.arm.isin((ACTUAL,BASE))],load(OUT/str(seed)),load(OBSERVED/str(seed)).query("arm==@NATURAL")))
    full=pd.concat(tab,ignore_index=True)
    f=file_metrics(full)
    mean=final_mean(f,seeds)
    ref=references().assign(seed="mean_seed")
    d=pd.concat((f.assign(seed=lambda r:r.seed.astype(str)),mean,ref),ignore_index=True)
    d.to_csv(OUT/"files.csv.gz",index=False,compression=GZIP)
    d.groupby([*GROUPS[:5],"seed"])[METRICS].mean().reset_index().to_csv(OUT/"absolute.csv",index=False)
    checks=[(ACTUAL,POINT),(BASE,HIST_BASE),(NATURAL,POINT),(POINT,HIST_BASE),
            (ACTUAL,BASE),(POINT,BASE),(POINT,"empirical"),(POINT,"fforma12"),(ACTUAL,"empirical"),(ACTUAL,"fforma12")]
    rng,exact,outputs=np.random.default_rng(914002),{},[]
    for tag,p in d.groupby([*GROUPS[:4],"seed"]):
        by={arm:v.set_index("file").sort_index() for arm,v in p.groupby("arm")}
        for arm,ref in checks:
            if arm not in by or ref not in by:
                continue
            a,b=by[arm],by[ref]
            assert a.index.equals(b.index)
            for met in MEASUREMENTS:
                v=pairs(a,b,met,rng)
                if not v:
                    continue
                if tag[3]=="pooled" and tag[4]=="mean_seed" and 3<=len(a)<=10:
                    n=len(a)
                    if n not in exact:
                        exact[n]=draws(n)
                    v["group_lo"],v["group_hi"]=interval(a[met].to_numpy(),b[met].to_numpy(),*exact[n])
                outputs.append(dict(zip([*GROUPS[:4],"seed"],tag),arm=arm,reference=ref,metric=met,**v))
    x=pd.DataFrame(outputs)
    x.to_csv(OUT/"paired.csv",index=False)
    save(OUT,code=digest(Path(__file__)),seeds=list(seeds),updates=480*len(seeds),
         fit={str(seed):digest(OUT/str(seed)/"receipt.json") for seed in seeds},
         new_native_denoises=0,new_confirmation_opened=0)
    print(x.query('seed=="mean_seed" and checkpoint==480 and rate=="pooled" and metric=="mse" and ((arm==@ACTUAL and reference==@POINT) or (arm==@BASE and reference==@HIST_BASE))')[
          ["domain","panel","arm","reference","effect_pct","group_lo","group_hi"]].round(5).to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds",nargs="+",type=int,choices=SEEDS,default=list(SEEDS))
    opts=parser.parse_args()
    seeds=tuple(dict.fromkeys(opts.seeds))
    setup()
    torch.manual_seed(SEED)
    OUT.mkdir(exist_ok=True)
    stack=assemble()
    for seed in seeds:
        fit_seed(seed,*stack)
    compare(seeds)
