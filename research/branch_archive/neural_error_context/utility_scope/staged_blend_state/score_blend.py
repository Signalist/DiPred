"""Measure real 20-frame losses, signed utility and file-paired effects."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from audit_exact_originals import draws, interval
from blend_state_model import ARMS, BASE
from fit_blend import HERE, OUT as FIT, SEEDS
from fit_history_action import NAME as HISTORY_ARM, OUT as HISTORY_FIT
from fit_phase import GZIP, points, save, trusted
from kinematics_data import digest
from score_coverage import references
from score_phase import pairs
from source_references import OUT as SOURCE_REFERENCES

KEYS=["domain","panel","checkpoint","rate","arm","file","seed"]
METRICS=["mse","first","early5","late5","dynamic","mean_field","lag1","lag4","fluctuation","fluct_corr","target_fluctuation"]
PAIRED=METRICS[:8]
PRIMARY=("scalar","signed","motion","base_only","observations",HISTORY_ARM)
REFS=(BASE,"source_lead","source_constant","history","native_staged","simple","direct",
      "empirical","fforma6","fforma12","persistence","past_mean")


def read(root,name):
    trusted(root,name)
    return pd.read_csv(root/name,low_memory=False)


def load(seeds,kind,include_history):
    arrays,parts,receipts=[],[],{}
    for seed in seeds:
        for fold in range(4) if kind=="source" else ["deployment"]:
            root=FIT/str(seed)/str(fold)
            arrays.append(read(root,"physical_leads.csv.gz"))
            parts.append(read(root,"actions.csv.gz"))
            receipts[f"{seed}/{fold}"]=digest(root/"receipt.json")
            if include_history:
                h=HISTORY_FIT/str(seed)/str(fold)
                arrays.append(read(h,"physical_leads.csv.gz"))
                receipts[f"history/{seed}/{fold}"]=digest(h/"receipt.json")
    f=pd.concat(arrays,ignore_index=True)
    labels=["domain","panel","arm","checkpoint","seed","input_sha256","lead"]
    assert not f.duplicated(labels).any()
    assert f.groupby(labels[:-1]).lead.nunique().eq(20).all()
    return f,pd.concat(parts,ignore_index=True),receipts


def file_view(raw):
    a=points(raw)
    by=a.groupby(KEYS)[METRICS].mean().reset_index()
    by["rate"]=by.rate.astype(str)
    pooled=by.assign(rate="pooled").groupby(KEYS)[METRICS].mean().reset_index()
    return pd.concat((by,pooled),ignore_index=True)


def add_references(file_view_,kind):
    available=file_view_[["domain","panel","checkpoint","rate","file"]].drop_duplicates()
    if kind=="source":
        r=file_view(read(SOURCE_REFERENCES,"physical_leads.csv.gz")).drop(columns="seed")
    else:
        prior=references().drop_duplicates()
        cols=[c for c in METRICS if c in prior]
        r=prior[[*KEYS[:-1],*cols]]
    paired=available.merge(r,on=["domain","panel","checkpoint","rate","file"],validate="one_to_many")
    assert not paired.duplicated(KEYS[:-1]).any()
    return paired.assign(seed="mean_seed")


def score(raw,seeds,kind,dest):
    by=file_view(raw)
    assert by.groupby(KEYS[:-1]).seed.nunique().eq(len(seeds)).all()
    avg=by.groupby(KEYS[:-1])[METRICS].mean().reset_index().assign(seed="mean_seed")
    avg=pd.concat((avg,add_references(by,kind)),ignore_index=True)
    result=pd.concat((by.assign(seed=lambda p:p.seed.astype(str)),avg),ignore_index=True)
    assert not result.duplicated(KEYS).any()
    result.to_csv(dest/"file_metrics.csv.gz",index=False,compression=GZIP)
    risks=result.groupby([*KEYS[:5],"seed"])[METRICS].mean().reset_index()
    risks.to_csv(dest/"absolute.csv",index=False)
    rng=np.random.default_rng(144213)
    exact,records={},[]
    for labels,p in result.groupby([*KEYS[:4],"seed"]):
        by={arm:t.set_index("file").sort_index() for arm,t in p.groupby("arm")}
        for arm in PRIMARY:
            if arm not in by:
                continue
            for ref in (*REFS,*PRIMARY):
                if ref==arm or ref not in by:
                    continue
                current,other=by[arm],by[ref]
                assert current.index.equals(other.index)
                for key in PAIRED:
                    item=pairs(current,other,key,rng)
                    if not item or not np.isfinite(item["effect_pct"]):
                        continue
                    n=len(current)
                    if labels[3]=="pooled" and labels[4]=="mean_seed" and 3<=n<=10:
                        if n not in exact:
                            exact[n]=draws(n)
                        item["group_lo"],item["group_hi"]=interval(current[key].to_numpy(),other[key].to_numpy(),*exact[n])
                    records.append(dict(zip([*KEYS[:4],"seed"],labels),arm=arm,reference=ref,metric=key,**item))
    contrasts=pd.DataFrame(records)
    contrasts.to_csv(dest/"paired.csv",index=False)
    slim=contrasts.query('rate=="pooled" and seed=="mean_seed" and metric=="mse"')
    macro=slim.groupby(["checkpoint","arm","reference"]).effect_pct.mean().reset_index()
    macro.to_csv(dest/"macro_mse_pct.csv",index=False)
    print(slim.query('checkpoint==480 and reference in ["fixed_blend","scalar","motion"]')[
          ["domain","panel","arm","reference","effect_pct","group_lo","group_hi"]].round(4).to_string(index=False))
    return result


def action_summary(actions,dest):
    variables=["along_energy","outside_energy","along_utility","outside_utility","total_utility"]
    keys=["domain","panel","rate","file","checkpoint","arm","seed"]
    f=actions.groupby(keys)[variables].mean().reset_index()
    pool=f.assign(rate="pooled").groupby(keys)[variables].mean().reset_index()
    g=pd.concat((f,pool),ignore_index=True)
    g.to_csv(dest/"file_actions.csv.gz",index=False,compression=GZIP)
    current=g.groupby([k for k in keys if k not in ("file","seed")])[variables].mean().reset_index()
    np.testing.assert_allclose(current.along_utility+current.outside_utility,current.total_utility,atol=8e-8,rtol=3e-4)
    current.to_csv(dest/"actions.csv",index=False)


def main(seeds,kind,include_history):
    dest=HERE/f"score_{kind}"
    dest.mkdir(exist_ok=True)
    raw,actions,identities=load(seeds,kind,include_history)
    score(raw,seeds,kind,dest)
    action_summary(actions,dest)
    save(dest,code=digest(Path(__file__)),seeds=seeds,kind=kind,run_receipts=identities,
         tiebreak_selection_uses_only_source=True,new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kind",choices=("source","development"),default="source")
    p.add_argument("--seeds",nargs="+",choices=SEEDS,type=int,default=[42])
    p.add_argument("--include-history",action="store_true")
    a=p.parse_args()
    main(tuple(dict.fromkeys(a.seeds)),a.kind,a.include_history)
