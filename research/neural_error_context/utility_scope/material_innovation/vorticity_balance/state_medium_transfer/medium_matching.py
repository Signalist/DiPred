"""Match training coverage using fixed physical summaries and Reynolds groups."""

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import torch

FEATURES=("velocity_rms","oscillation_rms","time_increment_rms")
DIMENSIONS=[f"{f}_{rate}" for f in FEATURES for rate in (1,2)]


def summarize(part):
    rows=part["rows"].reset_index(drop=True)
    v=part["x"]
    step=torch.as_tensor(rows.dt.to_numpy(),device=v.device,dtype=v.dtype)
    rms=v.square().mean((1,2,3,4)).sqrt()
    fluct=(v-v.mean(dim=2,keepdim=True)).square().mean((1,2,3,4)).sqrt()
    change=v.diff(dim=2).square().mean((1,2,3,4)).sqrt()/step
    return rows[["file","group","boundary","rate"]].assign(**dict(zip(FEATURES,torch.stack((rms,fluct,change)).cpu().numpy())))


def two_clock(meta):
    ids=meta.pivot(index=["group","file","boundary"],columns="rate",values="idx")
    assert set(ids)=={1,2} and not ids.isna().any().any()
    a=meta.pivot(index=["group","file","boundary"],columns="rate",values=list(FEATURES))
    a.columns=[f"{name}_{rate}" for name,rate in a.columns]
    a=a[DIMENSIONS]
    return a.join(ids.rename(columns={1:"fast",2:"slow"})).reset_index()


def pair_windows(raw_first,raw_second,fold):
    first,second=(two_clock(meta.assign(idx=meta.index)) for meta in (raw_first,raw_second))
    per_trajectory=[f.groupby(["group","file"],as_index=False)[DIMENSIONS].median() for f in (first,second)]
    transform=pd.concat(per_trajectory,ignore_index=True)
    L=np.log(transform[DIMENSIONS].clip(lower=1e-8))
    scale=(L.quantile(.75)-L.quantile(.25)).clip(lower=.02)
    center=L.median()

    def descriptor(v):
        return ((np.log(v[DIMENSIONS].clip(lower=1e-8))-center)/scale).to_numpy()

    pairs,records={},[]
    for group in sorted(set(first.group)&set(second.group)):
        lhs,rhs=(p[p.group.eq(group)].reset_index(drop=True) for p in per_trajectory)
        cost=cdist(descriptor(lhs),descriptor(rhs),metric="euclidean")
        ia,ib=linear_sum_assignment(cost)
        for i,j in zip(ia,ib):
            fa,fb=(part.iloc[k].file for part,k in ((lhs,i),(rhs,j)))
            ta=first[first.file.eq(fa)&first.group.eq(group)].reset_index(drop=True)
            tb=second[second.file.eq(fb)&second.group.eq(group)].reset_index(drop=True)
            dc=cdist(descriptor(ta),descriptor(tb),metric="euclidean")
            wa,wb=linear_sum_assignment(dc)
            schedule=[]
            for u,v in zip(wa,wb):
                x,y=ta.iloc[u],tb.iloc[v]
                a,b=(tuple(int(o[k]) for k in ("fast","slow")) for o in (x,y))
                schedule.append((a,b))
                row=dict(fold=fold,pair=len(pairs),group=int(group),measured_file=fa,numerical_file=fb,
                         measured_boundary=int(x.boundary),numerical_boundary=int(y.boundary),
                         original_match_cost=float(cost[i,j]),window_match_cost=float(dc[u,v]))
                row.update({f"{mode}_{feature}":float(item[feature]) for mode,item in (("measured",x),("numerical",y))
                            for feature in DIMENSIONS})
                records.append(row)
            assert schedule
            pairs[len(pairs)]=schedule
    assert len(pairs)>=4
    table=pd.DataFrame(records)
    assert table.groupby("measured_file").numerical_file.nunique().eq(1).all()
    assert table.groupby("numerical_file").measured_file.nunique().eq(1).all()
    return pairs,table


def ordered_draws(matches,size_first,updates,seed):
    draws={"measured":[],"numerical":[],"mixed":[]}
    rng=np.random.default_rng(seed)
    for _ in range(updates):
        selected=rng.choice(sorted(matches),4,replace=False)
        picked=[matches[i][rng.integers(len(matches[i]))] for i in selected]
        mixture=set(rng.choice(4,2,replace=False).tolist())
        for mode in draws:
            ids=[]
            for j,(a,b) in enumerate(picked):
                if mode=="numerical" or (mode=="mixed" and j in mixture):
                    ids.extend(k+size_first for k in b)
                else:
                    ids.extend(a)
            assert len(ids)==len(set(ids))==8
            draws[mode].append(ids)
    return draws


def matched_ids(matches,size_first):
    first=sorted({j for value in matches.values() for a,_ in value for j in a})
    second=sorted({j+size_first for value in matches.values() for _,b in value for j in b})
    assert len(first)==len(second)
    return dict(measured=first,numerical=second,mixed=first+second)
