"""Score the common-run 480/960 comparison and quantify repeated-start numerical drift."""

import pandas as pd

from acquire_poitiers import sha_file
from budget_private import MODES, OUT, STEPS
import fit_direct_control as direct
from fit_horizon_state import add_rows, fixed_forecast, open_cache, save_receipt, verify
from fit_measured_scope import with_columns
import fit_private as private
from fit_signed_state import inputs
from initial_inputs import KEYS, fields, fold, sources
from physical_scores import fit_scores
from run_innovations import read_json
from score_components import checked
from score_external import GZIP
from score_horizon import reference_table


def run():
    p, groups, middle, _ = sources()
    bank=fields((*p.values(),middle))
    item=open_cache()
    keys=["scope","file","boundary","rate","lead"]
    rx,logs,parity,fits=[],[],[],{}
    for k,held in enumerate(groups):
        _,_,_,panel,legal,ids,scope=fold(p,held,middle,k)
        frozen=item["folds"][k]
        assert frozen["outer_rows"]==legal["rows"][KEYS].to_dict("records")
        fit,first=(frozen[x].cuda() for x in ("primary_outer","seed_outer"))
        cues=private.pack(legal,bank,fit,first)
        point=fixed_forecast(fit,first).cpu()
        target=inputs(panel,ids)
        for arm in MODES:
            tag=f"{k}/{arm}"
            path=OUT/tag
            meta=verify(path)
            assert meta["definition"]==sha_file(OUT/"definition.json") and meta["updates"]==960
            fits[tag]=sha_file(path/"receipt.json")
            baseline=direct.OUT/"42" if arm=="immediate_query" else private.OUT/("credit/42" if arm=="recurrent_stop" else "main/42")
            previous=baseline/str(k) if arm=="immediate_query" else baseline/str(k)/arm
            order=read_json(path/"order.json")
            assert order[:480]==read_json(previous/"order.json") and len(order)==960
            old=pd.read_csv(previous/"train.csv")
            now=pd.read_csv(path/"train.csv").iloc[:480]
            assert old.mse.iloc[0]==now.mse.iloc[0]
            log_delta=(old.mse-now.mse).abs()
            logs.append(dict(arm=arm,fold=k,mse_change_max_fixed_scale=log_delta.max(),
                             mse_change_relative_mean=log_delta.mean()/old.mse.mean()))
            for epoch in STEPS:
                if arm=="immediate_query":
                    delta=direct.test(path,cues,epoch)
                else:
                    delta,_=private.predict(private.load(path,epoch),cues,arm)
                forecast=point+delta
                assert (forecast[:,:,0]==point[:,:,0]).all()
                add_rows(rx,target,[(arm,epoch,forecast)],scope,42,k)
    current=with_columns(pd.DataFrame(rx))
    for arm in MODES:
        folder=direct.OUT/"42" if arm=="immediate_query" else private.OUT/("credit/42" if arm=="recurrent_stop" else "main/42")
        old=checked(folder,"physical_leads.csv.gz").query("arm==@arm and checkpoint==480")
        new=current.query("arm==@arm and checkpoint==480")
        grouped=old.merge(new,on=keys,validate="one_to_one")
        assert len(grouped)==len(old)==len(new)
        grouped["abs_delta"]=(grouped.mse_y-grouped.mse_x).abs()
        for (scope,rate),v in grouped.groupby(["scope","rate"]):
            parity.append(dict(arm=arm,scope=scope,rate=rate,max_abs_mse_m2_s2=v.abs_delta.max(),
                               per_lead_abs_mean_mse_m2_s2=v.abs_delta.mean(),
                               absolute_relative_window_mse_change=(v.mse_y.mean()-v.mse_x.mean())/v.mse_x.mean()))
    pd.DataFrame(parity).to_csv(OUT/"repeat_start_drift.csv",index=False)
    pd.DataFrame(logs).to_csv(OUT/"training_repeat_start_drift.csv",index=False)
    other=reference_table()
    pairs=[(a,"joint_by_rate_lead") for a in MODES]
    pairs.extend(("recurrent_seed",b) for b in MODES[1:])
    pairs.append(("parallel_seed","immediate_query"))
    fit_scores(pd.concat((current,other),ignore_index=True),pairs,STEPS).to_csv(OUT/"paired.csv",index=False)
    same_run=current.assign(arm=lambda q:q.arm+"_"+q.checkpoint.astype(str),checkpoint=0)
    extensions=[(arm+"_960",arm+"_480") for arm in MODES]
    fit_scores(same_run,extensions,(0,)).to_csv(OUT/"within_run_extension.csv",index=False)
    current.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    save_receipt(OUT,"receipt.json",definition=sha_file(OUT/"definition.json"),score_code=sha_file(__file__),fits=fits,
                 updates=len(fits)*960,new_updates_after_old_budget=len(fits)*480,
                 independently_repeated_first_480_bitwise=False,new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    run()
