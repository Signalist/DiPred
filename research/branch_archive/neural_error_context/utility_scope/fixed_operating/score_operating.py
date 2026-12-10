"""Retain matched physical lead scores, conditional pairs, and isolated direction oracles."""
import itertools
import json

import numpy as np
import pandas as pd
import torch

from operating_data import HERE, ARMS, DIRECTIONS, CONTROLS, VALID, extract
from fit_operating import KEYS,STRATUM,METRICS,assemble,loss

MATCH_KEYS = ["role","domain","rate","file","member"]
MOMENTS = ["energy","alignment","unit_utility","oracle","negative_oracle","remaining_fraction"]
BANDS = ["window","local","dynamic"]

def file_mean(table, cols, keys):
    return table.groupby(keys+["file"])[cols].mean().groupby(level=keys).mean()

def original_timing():
    base = HERE.parents[1]
    with (base/"sim_validation_cache.json").open() as h:
        index = pd.DataFrame(json.load(h)["records"])
    return index[["domain","file","rate","dt"]].drop_duplicates().set_index(["domain","file","rate"]).dt

def match_conditions(available):
    selected = []
    for ident,table in available.groupby(MATCH_KEYS):
        ordered = table.sort_values(["interface","origin"])
        mid = len(ordered)//2
        lo, hi = ordered.iloc[:mid],ordered.iloc[-mid:] if mid else ordered.iloc[:0]
        candidates = []
        for a,b in itertools.product(lo.itertuples(),hi.itertuples()):
            motion_gap = abs(a.log_activity-b.log_activity)
            energy_gap = abs(a.log_direction_energy-b.log_direction_energy)
            if abs(a.origin-b.origin) < 20*a.rate or motion_gap > np.log(1.35) or a.interface>=b.interface:
                continue
            candidates.append((motion_gap+.25*energy_gap,a.origin,b.origin,motion_gap,energy_gap,a,b))
        seen = set()
        for _,_,_,motion_gap,energy_gap,a,b in sorted(candidates,key=lambda t:t[:3]):
            if a.Index in seen or b.Index in seen:
                continue
            seen.update((a.Index,b.Index))
            selected.append(dict(zip(MATCH_KEYS,ident), low_origin=a.origin, high_origin=b.origin,
                                 low_id=a.Index,high_id=b.Index,motion_ratio=np.exp(motion_gap),
                                 energy_ratio=np.exp(energy_gap),interface_difference=b.interface-a.interface))
    return pd.DataFrame(selected)

def outcomes(table, scores, opportunity):
    for arm in ("native","strong_direct","ridge","logit","signed","unsigned","history"):
        fm = scores[arm][:,0].mean(1)
        ref = scores["history_center"][:,0].mean(1)
        table[f"hi_{arm}"] = (ref-fm)[table.high_id]
        table[f"lo_{arm}"] = (ref-fm)[table.low_id]
    for k,quantity in zip(MOMENTS,opportunity[:,0,DIRECTIONS.index("native")].T):
        table[f"hi_{k}"] = quantity[table.high_id]
        table[f"lo_{k}"] = quantity[table.low_id]
    base = scores["history_center"][:,0].mean(1)
    table["paired_base"] = .5*(base[table.high_id]+base[table.low_id])
    return table

def ci(delta,base,rng):
    a = np.asarray(delta)
    b = np.asarray(base)
    if len(a)<2:
        return np.nan,np.nan
    sampling = rng.integers(0,len(a),size=(4000,len(a)))
    return np.quantile(100*a[sampling].mean(1)/b[sampling].mean(1),[.025,.975])

def cond_summary(table):
    vals=[]
    for scope,t in (("motion_matched",table),("motion_energy_matched",table[table.energy_ratio<=1.35])):
        for (role,domain,rate),h in t.groupby(STRATUM):
            for c in [col[3:] for col in h if col.startswith("hi_")]:
                g = h.assign(delta=h[f"hi_{c}"]-h[f"lo_{c}"])
                f = g.groupby("file")[["delta","paired_base"]].mean()
                lo,hi=ci(f.delta,f.paired_base,np.random.default_rng(468))
                vals.append(dict(scope=scope,role=role,domain=domain,rate=rate,metric=c,files=len(f),pairs=len(h),
                                 difference_pp=100*f.delta.mean()/f.paired_base.mean(),low=lo,high=hi))
    return pd.DataFrame(vals)

def data_rows(names, score, tab):
    out=[]
    for arm in names:
        entries=score[arm]
        rows=tab.loc[tab.index.repeat(20)].reset_index(drop=True).copy()
        rows["arm"]=arm
        rows["lead"]=np.tile(np.arange(1,21),len(tab))
        for i,metric in enumerate(METRICS):
            rows[metric]=entries[:,i].flatten()
        rows.loc[rows.lead<=1,"lag1"]=np.nan
        rows.loc[rows.lead<=4,"lag4"]=np.nan
        out.append(rows)
    return pd.concat(out,ignore_index=True)

def exact_registered_controls(tab, fs):
    registration = HERE.parent/"spatial_evaluation"
    requested = ("simple_refit","last","mean","plain_no_update","linear")
    control = []
    ids = KEYS+["lead"]
    for role in VALID:
        path = registration/f"{role}_base1200_leads.csv.gz"
        data = pd.read_csv(path,low_memory=False)
        if "member" not in data:
            data["member"]=0
        data["member"]=data.member.fillna(0).astype(int)
        rows = tab[tab.role==role]
        exact = rows.loc[rows.index.repeat(20)].reset_index().copy()
        exact["lead"] = np.tile(np.arange(1,21),len(rows))
        ind=exact["index"].to_numpy()
        lead=exact.lead.to_numpy()-1
        for name in ("native","strong_direct","ridge","logit","fforma6"):
            actual = exact[ids].merge(data[data.arm.eq(name)][ids+["mse"]],on=ids,validate="one_to_one",how="left")
            assert np.isfinite(actual.mse).all()
            generated = fs[name][ind,0,lead]
            if name in ("ridge","logit"):
                scores=actual.assign(generated=generated).groupby(["domain","file","rate"])[["mse","generated"]].mean()
                error=(scores.generated/scores.mse-1).abs().max()
                assert error<6e-4,(role,name,error)
            else:
                assert np.allclose(actual.mse,generated,rtol=4e-4,atol=4e-8),name
        for name in requested:
            d = data[data.arm.eq(name)][ids+list(METRICS)]
            which = exact.drop(columns="index").merge(d,on=ids,validate="one_to_one",how="left")
            if not which.mse.notna().all():
                assert name=="linear"
                continue
            control.append(which.assign(arm=name))
    return pd.concat(control,ignore_index=True)

def summarize(raw, target):
    keys=STRATUM+["file","arm"]
    f=raw.groupby(keys)[list(METRICS)].mean()
    for name,test in (("first",raw.lead==1),("early5",raw.lead<=5),("late5",raw.lead>=16)):
        f[name]=raw[test].groupby(keys).mse.mean()
    cols=list(f.columns)
    f.to_csv(HERE/"files.csv.gz")
    f.groupby(level=STRATUM+["arm"]).mean().to_csv(HERE/"domains.csv")
    res=[]
    for ident,window in f.reset_index().groupby(STRATUM):
        for c in cols:
            ab=window.pivot(index="file",columns="arm",values=c)
            a = ab[target]
            for ref in ab:
                b=ab[ref]
                lo,hi=ci(b-a,b,np.random.default_rng(663))
                res.append(dict(zip(STRATUM,ident),metric=c,reference=ref,candidate=a.mean(),benchmark=b.mean(),
                                gain=100*(1-a.mean()/b.mean()),lo=lo,hi=hi,files=len(a)))
    pd.DataFrame(res).to_csv(HERE/"comparisons.csv",index=False)

def run():
    d={role:extract(role) for role in VALID}
    tab,(u,m) = assemble(VALID,d,"cpu")
    source_ref = torch.cat([d[r]["reference"] for r in VALID]).numpy()
    oracle = torch.cat([d[r]["oracle"] for r in VALID]).numpy()
    timing = original_timing()
    tab["dt"] = [timing.get((a,b,c),np.nan) if role=="sim_validation" else dt
                 for role,a,b,c,dt in zip(tab.role,tab.domain,tab.file,tab.rate,tab.get("dt",pd.Series(np.nan,index=tab.index)))]
    cue = u[:,0,:].numpy()
    causal = tab.assign(log_activity=cue[:,0], log_direction_energy=cue[:,5],interface=cue[:,9])
    pair = match_conditions(causal)
    pair.to_csv(HERE/"legal_pair_ids.csv",index=False)
    active = pd.read_csv(HERE/"source_coefficients.csv.gz")
    fs={k:x for k,x in zip(CONTROLS,source_ref.transpose(1,0,2,3))}
    for arm in active.arm.unique():
        pick=active.loc[active.arm.eq(arm),KEYS+["coefficient"]]
        c = tab[KEYS].merge(pick,on=KEYS,validate="one_to_one",how="left").coefficient.to_numpy()
        assert np.isfinite(c).all()
        key = ARMS.index(arm) if arm in ARMS else (3 if arm=="constant_history" else 0)
        fs[arm] = loss(m[:,key],torch.as_tensor(c,dtype=m.dtype)).numpy()
    all_names = list(fs)
    base_rows = data_rows(all_names,fs,tab)
    registered = exact_registered_controls(tab,fs)
    raw = pd.concat((base_rows,registered),ignore_index=True)
    raw.to_csv(HERE/"physical_leads.csv.gz",index=False)
    summarize(raw,"signed")
    shots=[]
    for i,band in enumerate(BANDS):
        for j,arm in enumerate(DIRECTIONS):
            base = fs["history_center"][:,1 if band=="dynamic" else 0].mean(1)
            x = causal.assign(band=band,direction=arm,base=base)
            for k,metric in enumerate(MOMENTS):
                x[metric] = oracle[:,i,j,k]
            shots.append(x)
    chances = pd.concat(shots,ignore_index=True)
    chances.to_csv(HERE/"oracle_windows.csv.gz",index=False)
    total = file_mean(chances,["base"]+MOMENTS,STRATUM+["band","direction"])
    total["oracle_pct"] = 100*total.oracle/total.base
    total["negative_oracle_pct"] = 100*total.negative_oracle/total.oracle
    total["actual_unit_pct"] = 100*total.unit_utility/total.base
    total.to_csv(HERE/"oracle_domains.csv")
    pair = outcomes(pair,fs,oracle)
    pair.to_csv(HERE/"conditional_pairs.csv",index=False)
    cond_summary(pair).to_csv(HERE/"conditional_summary.csv",index=False)
    ix=tab.forcing_hz.notna()
    cc=raw.loc[raw.forcing_hz.notna()]
    physical = cc.groupby(["rate","reynolds_number","forcing_hz","dt","file","arm"]).mse.mean().unstack()
    physical.to_csv(HERE/"controlled_conditions.csv")
    print("Matched windows:",2*len(pair),"Named forcing windows:",int(ix.sum()),"Source validation windows:",len(tab),flush=True)

if __name__=="__main__":
    run()
