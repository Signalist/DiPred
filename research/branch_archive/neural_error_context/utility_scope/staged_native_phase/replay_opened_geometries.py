"""Replay frozen predictions on a previously scored cohort with no Native reissue."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from audit_exact_originals import draws, interval
from build_relative_source import OUT as SOURCE
from dataset_v5 import LOCAL, ROOT
from dense_hindcast import support_error
from direction_data import physical
from episode_data import Support
from fit_block_state import SEEDS
from fit_dynamic import setup
from fit_phase import GZIP, output_rows, save, trusted
from history_basis import XOnlyCenter
from infer_history_route import from_fields as history_forecast
from kinematics_data import digest
from prepare_members import hash_array
from revision_data import Context
from score_phase import pairs
from state_data import CHECKPOINT

from fit_phase_order import HERE
from infer_staged_phase import pack, read

OUT = HERE/"opened_geometries"
ORD = "causal_direct"
NEW = "ordered_lag1"
HISTORY = "history_staged"
EARLY = "early_axis_scalar"
OLD = ("native","simple_refit","strong","H","empirical","spectral_history","fforma12","stack12","exact12_42",
       "neural/mixed/signed/42","anchor/multi/signed/42","weighted12_42")
KEY = ["domain","file","origin","rate"]
METRICS = ("mse","first","early5","late5","dynamic","mean_field","lag1","lag4","fluctuation","fluct_corr")


def verified():
    plan=ROOT/"replication_cache.json"
    raw=json.loads(plan.read_text())
    origin=json.loads((ROOT/"replication_lineage.json").read_text())
    eligible={(r["domain"],r["file"]) for r in origin["files"] if r["unique"]}
    assert len(eligible)==50 and len(raw["records"])==100
    assert raw["DiPred"]==digest(CHECKPOINT) and raw["sampler"]==[99,66,33,0]
    trusted(SOURCE,"folds.csv.gz")
    already=pd.read_csv(SOURCE/"folds.csv.gz")
    used_x,used_y=set(already.input_sha256),set(already.target_sha256)
    records, rows, omitted = [],[],[]
    for cohort in raw["records"]:
        physical_file=cohort["domain"],cohort["file"]
        assert physical_file in eligible
        path=LOCAL/"replication"/cohort["cache"]
        assert digest(path)==cohort["sha256"]
        r=torch.load(path,map_location="cpu",weights_only=True)
        assert hash_array(r["x"])==cohort["x_sha256"] and hash_array(r["y"])==cohort["y_sha256"]
        accepted=[]
        for i,(x,y,o,frame) in enumerate(zip(r["x"],r["y"],cohort["origins"],cohort["raw_boundary"])):
            xh,yh=hash_array(x.contiguous()),hash_array(y.contiguous())
            info=dict(domain=cohort["domain"],file=cohort["file"],origin=o,rate=cohort["rate"],dt=cohort["dt"],
                      input_sha256=xh,target_sha256=yh,raw_boundary=frame)
            if xh in used_x or yh in used_y:
                omitted.append(info)
            else:
                rows.append(info)
                accepted.append(i)
        if accepted:
            records.append({k:v[accepted] for k,v in r.items()})
    roster=pd.DataFrame(rows)
    assert not roster.duplicated(KEY).any()
    archive={k:torch.cat([r[k] for r in records]) for k in records[0]}
    return roster,archive,omitted,digest(plan)


@torch.inference_mode()
def issue_old(roster,archive):
    h,context,aux = XOnlyCenter(),Context(),Support()
    assert h.issue.native is None
    output=[]
    for domain,r in roster.groupby("domain"):
        idx=r.index.to_numpy()
        all_= {k:v[idx] for k,v in archive.items()}
        # No target is passed to either inference path.
        fields={"x":all_["x"],"native":all_["b"],"simple_refit":all_["simple"]}
        legal_history,errors,chosen=[],[],[]
        for x,b,v in zip(all_["x"].split(6),all_["b"].split(6),all_["v"].split(6)):
            a=x.cuda()
            _,book=context(a,b.cuda(),v.cuda(),benchmarks=True)
            chosen.append(book["ordinary_ridge"].cpu())
            legal_history.append(physical(h(a)[0]).cpu())
            errors.append(support_error(a,aux).cpu())
        fields["strict_history"]=torch.cat(legal_history)
        fields["error"]=torch.cat(errors)
        fields["ordinary_ridge"]=torch.cat(chosen)
        rows=r.assign(panel=domain,phase="opened_replication",role="development")
        p=pack(rows,fields)
        baseline=p.anchor.cpu()
        truth=all_["y"]
        for seed in SEEDS:
            two=read(p,seed,(ORD,NEW))
            hist=history_forecast(rows,{k:fields[k] for k in ("x","error","strict_history")},seed)
            staged=[(name,v["forecast"]) for name,v in two.items()]
            staged.extend(((HISTORY,hist["prediction"]),(EARLY,baseline),("native_check",fields["native"]),
                           ("strict_xonly",fields["strict_history"])))
            for name,f in staged:
                output_rows(output,rows,name,480,seed,f,truth,baseline)
        print(domain,len(r),"cached cases",flush=True)
    return pd.DataFrame(output)


def collapse(raw):
    grouping=[*KEY,"arm","seed"]
    stats=raw.groupby(grouping)[list(METRICS[:1]+METRICS[4:])].mean()
    for n,idx in (("first",raw.lead.eq(1)),("early5",raw.lead.le(5)),("late5",raw.lead.ge(16))):
        stats[n]=raw[idx].groupby(grouping).mse.mean()
    return stats.reset_index()


def report(new,old):
    frame=collapse(new).assign(seed=lambda z:z.seed.astype(str))
    stored=collapse(old.assign(seed="published"))
    check_key=[*KEY,"lead"]
    baseline=new[new.arm.eq("native_check") & new.seed.eq(42)][[*check_key,"mse"]]
    reference=old[old.arm.eq("native")][[*check_key,"mse"]]
    comp=baseline.merge(reference,on=check_key,validate="one_to_one",suffixes=("","_previous"))
    assert len(comp)==len(baseline)==len(reference)
    np.testing.assert_allclose(comp.mse,comp.mse_previous,atol=3e-8,rtol=3e-6)

    current=frame[frame.arm.ne("native_check")].groupby([*KEY,"arm"])[list(METRICS)].mean().reset_index()
    frame=pd.concat((current,stored.drop(columns="seed")),ignore_index=True)
    assert frame.groupby(KEY).arm.nunique().nunique()==1
    eq_rate=frame.groupby(["domain","rate","arm","file"])[list(METRICS)].mean().reset_index()
    pooled=eq_rate.assign(rate="all").groupby(["domain","rate","arm","file"])[list(METRICS)].mean().reset_index()
    g=pd.concat((eq_rate,pooled),ignore_index=True)
    g.to_csv(OUT/"files.csv.gz",index=False,compression=GZIP)
    g.groupby(["domain","rate","arm"])[list(METRICS)].mean().reset_index().to_csv(OUT/"absolute.csv",index=False)
    rng,exact,reports=np.random.default_rng(402416),{},[]
    for (d,clock),query in g.groupby(["domain","rate"]):
        f=query.set_index(["arm","file"])
        for arm in (NEW,ORD):
            a=f.xs(arm,level="arm")
            for c in (ORD,HISTORY,EARLY,"strict_xonly",*OLD):
                if c==arm:
                    continue
                b=f.xs(c,level="arm")
                assert a.index.equals(b.index)
                for m in METRICS[:-1]:
                    v=pairs(a,b,m,rng)
                    if v and clock=="all" and len(a)<=10:
                        n=len(a)
                        if n not in exact:
                            exact[n]=draws(n)
                        lo,hi=interval(a[m].to_numpy(),b[m].to_numpy(),*exact[n])
                        v.update(group_lo=lo,group_hi=hi)
                    if v:
                        reports.append(dict(domain=d,rate=clock,arm=arm,reference=c,metric=m,**v))
    s=pd.DataFrame(reports)
    s.to_csv(OUT/"paired.csv",index=False)
    axis=["domain","rate","arm","lead","file"]
    a=pd.concat((new[new.arm.ne("native_check")],old),ignore_index=True).groupby(axis).mse.mean()
    a.groupby(level=axis[:-1]).mean().reset_index().to_csv(OUT/"curves.csv",index=False)
    return float((comp.mse-comp.mse_previous).abs().max())


if __name__=="__main__":
    setup()
    OUT.mkdir(exist_ok=True)
    roster,bank,removed,identity=verified()
    roster.to_csv(OUT/"roster.csv",index=False)
    new=issue_old(roster,bank)
    new.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    previous=ROOT/"unified_replication_point.csv.gz"
    old=pd.read_csv(previous,low_memory=False)
    old=old[old.arm.isin(OLD)].merge(roster[KEY],on=KEY,validate="many_to_one")
    score_check=report(new,old)
    save(OUT,code=digest(Path(__file__)),protocol=digest(HERE/"TRANSFER_PROTOCOL.md"),older_point=digest(previous),
         exposed_cache=identity,old_lineage=digest(ROOT/"replication_lineage.json"),accepted_cases=len(roster),
         overlap_removed=removed,old_opened_archive=True,native_risk_match_max=score_check,updates=0,
         new_native_denoises=0,new_confirmation_opened=0)
