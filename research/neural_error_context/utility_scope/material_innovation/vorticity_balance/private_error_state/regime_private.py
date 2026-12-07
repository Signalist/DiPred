"""Test source-defined observable strata without using labels to choose them."""

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file
from detail_state import pack_detail
from fit_horizon_state import open_cache,save_receipt
from fit_private import OUT as FIT,ROOT
from initial_inputs import KEYS,fields,fold,observed,sources
from regime_data import HISTORY
from sampling_context.score_context import boot,gain
from score_components import checked

OUT=ROOT/"regime_diagnostic"
FEATURES=("observed_acceleration","native_history_gap","fine_seed_share")
PAIRS=(("recurrent_seed","parallel_seed"),("recurrent_seed","recurrent_stop"))
METRICS=("mse","early","dynamic")


def measures(part,x,seed):
    rate=torch.as_tensor(part["rows"]["dt"].to_numpy(),device=x.device,dtype=x.dtype)
    accel=x.diff(n=2,dim=2).square().mean((1,2,3,4)).sqrt()/rate.square()
    native=(part["refs"]["native"]-part["refs"][HISTORY]).square().mean((1,2,3,4)).sqrt()
    fine=pack_detail(seed).square().mean(dim=(1,2,3,4))/seed.square().mean((1,2,3)).clamp_min(1e-12)
    return pd.DataFrame(torch.stack((accel,native,fine),dim=1).cpu().tolist(),columns=FEATURES)


def quantiles(pairs,seed=92405):
    rnd=np.random.default_rng(seed)
    draw=rnd.integers(0,len(pairs),(4000,len(pairs)))
    means=pairs[draw].mean(1)
    return tuple(np.quantile(means,[.025,.975]))


def subgroup(q):
    between,within=[],[]
    for feature in FEATURES:
        for (scope,rate),data in q.groupby(["scope","rate"]):
            for metric in METRICS:
                labels=data.groupby(["group","file","arm",f"high_{feature}"])[metric].mean().unstack("arm")
                for a,b in PAIRS:
                    available=labels[[a,b]].dropna()
                    for flag,r in available.groupby(level=-1):
                        if len(r)>=2:
                            between.append(dict(scope=scope,rate=rate,feature=feature,metric=metric,arm=a,reference=b,
                                                high=flag,**boot(r.droplevel(-1),gain)))
                    diff=(available[b]-available[a]).unstack(-1)
                    both=diff.dropna()
                    if len(both)>=2:
                        effect=(both[True]-both[False]).to_numpy()
                        lo,hi=quantiles(effect)
                        within.append(dict(scope=scope,rate=rate,feature=feature,metric=metric,arm=a,reference=b,
                                           files=len(both),high_minus_low_gain_m2_s2=effect.mean(),
                                           file_lo_m2_s2=lo,file_hi_m2_s2=hi))
    return pd.DataFrame(between),pd.DataFrame(within)


@torch.inference_mode()
def run():
    p,groups,middle,archive=sources()
    bank=fields((*p.values(),middle))
    data=open_cache()
    obs,refs=[],[]
    for f,held in enumerate(groups):
        _,_,src,_,legal,_,scope=fold(p,held,middle,f)
        cached=data["folds"][f]
        assert cached["train_rows"]==src["rows"][KEYS].to_dict("records")
        assert cached["outer_rows"]==legal["rows"][KEYS].to_dict("records") and cached["scope"]==scope
        tr=src["rows"][KEYS].reset_index(drop=True).join(measures(src,observed(src,bank),cached["seed_train"].cuda()))
        te=legal["rows"][KEYS].reset_index(drop=True).join(measures(legal,observed(legal,bank),cached["seed_outer"].cuda()))
        per_file=tr.groupby(["rate","file"])[list(FEATURES)].mean()
        threshold=per_file.groupby(level="rate").median()
        refs.extend(dict(fold=f,scope=scope,rate=i,**values) for i,values in threshold.to_dict("index").items())
        for name in FEATURES:
            te[f"high_{name}"]=te[name]>te.rate.map(threshold[name])
        obs.append(te.assign(fold=f,scope=scope))
    visible=pd.concat(obs,ignore_index=True)
    by_seed=[]
    for seed in (42,7,109):
        for tag,arm in (("main",("recurrent_seed","parallel_seed")),("credit",("recurrent_stop",))):
            home=FIT/tag/str(seed)
            raw=checked(home,"physical_leads.csv.gz").query("arm in @arm and checkpoint==480").copy()
            raw["early"]=raw.mse.where(raw.lead.between(2,5))
            by_seed.append(raw)
    keys=["scope","fold",*KEYS]
    losses=pd.concat(by_seed,ignore_index=True).groupby(keys+["arm"],as_index=False)[list(METRICS)].mean()
    joined=losses.merge(visible,on=keys,validate="many_to_one")
    assert len(joined)==len(losses) and joined.groupby(keys).arm.nunique().eq(3).all()
    a,b=subgroup(joined)
    visible.to_csv(OUT/"legal_features.csv",index=False)
    pd.DataFrame(refs).to_csv(OUT/"source_thresholds.csv",index=False)
    a.to_csv(OUT/"between_originals.csv",index=False)
    b.to_csv(OUT/"within_originals.csv",index=False)
    save_receipt(OUT,"receipt.json",code=sha_file(__file__),protocol=sha_file(OUT/"PROTOCOL.md"),data=archive,
                 new_native_denoises=0,new_confirmation_opened=0,used_for_model_selection=False)


if __name__=="__main__":
    run()
