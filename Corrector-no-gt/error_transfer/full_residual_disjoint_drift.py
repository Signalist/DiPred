"""Do changes in true past error predict later changes after removing file and lead biases?"""
from itertools import combinations
import json
import numpy as np
import pandas as pd
import torch
from .data import Episodes, ROOT, groups
from .full_residual_matched_age import predict_without_source_donors
from .single_forecast import Forecast
from .stacked_transport import IssuedDraw
from wake_audit.evaluate import configure


# Each entry denotes a two-component physical field after origin and time contrasts.
ARMS = dict(issued=[0],present=[0,1],history=[0,1,2,3,4],measured_history=[0,1,2,3,4,5],
            measured_only=[5])


@torch.inference_mode()
def collect(model,draw,ds,role,seed):
    index,stats = [],[]
    for batch in groups(ds.cases(200,role,seed),4 if role=="fit" else 2):
        assert len({r["file"] for r in batch})==1
        seq = ds.load(batch,200)
        x = seq[:,:,:20].contiguous()
        previous = x
        raws,labels = [],[]
        def read(_,args):
            labels.append(int(args[1][0]))
        def issued(t,h,p):
            nonlocal previous
            assert torch.equal(previous,h) and t==20*len(raws)
            previous = p
            raws.append(draw.field)
        hook = draw.native.net.net.register_forward_pre_hook(read)
        try:
            if role=="fit":
                p = predict_without_source_donors(model,x,10,batch,issued)
            else:
                p = model(x,200,observe=issued)
        finally:
            hook.remove()
        assert labels==[99,66,33,0]*10
        b = torch.cat(raws,2)
        y = seq[:,:,20:]
        prefix_trend = x[:,:,10:].mean(2)-x[:,:,:10].mean(2)
        for span in (10,20):
            # Current difference uses only the newest two groups and the previous
            # difference uses two strictly earlier groups. No measured field appears twice.
            reduced = [v.unflatten(2,(-1,span)).mean(3) for v in (p,b,y-p)]
            for win in range(2,11):
                end = (20*win)//span-1
                if end<3:
                    continue
                now_p,now_b,now_e = [v[:,:,end]-v[:,:,end-1] for v in reduced]
                past_p,past_b,past_e = [v[:,:,end-2]-v[:,:,end-3] for v in reduced]
                fields = torch.cat([now_p,now_b,past_p,past_b,prefix_trend,past_e,now_e],1).double()
                for i,j in combinations(range(len(batch)),2):
                    early,late = batch[i],batch[j]
                    if late["start"]-early["start"] < 220:
                        continue
                    z = (fields[j]-fields[i]).flatten(1)
                    stats.append((z@z.T/z.size(1)).cpu().numpy())
                    index.append(dict(role=role,seed=seed,file=early["file"],condition=early["re"],
                                      early=early["start"],late=late["start"],span=span,window=win))
    return pd.DataFrame(index),np.stack(stats)


def fit(s):
    axes = range(2)
    fitted = {}
    for arm,blocks in ARMS.items():
        ids = [2*g+k for g in blocks for k in axes]
        xx = s[np.ix_(ids,ids)]
        ridge = .03*np.maximum(xx.diagonal(),xx.diagonal().mean()*.001)
        w = np.linalg.solve(xx+np.diag(ridge)+np.eye(len(ids))*1e-15,s[ids,-2:])
        fitted[arm] = (ids,w)
    return fitted


def apply(d,m,models,fold):
    rows = []
    for arm,(ids,w) in models.items():
        dot = .5*np.einsum("fc,nfc->n",w,m[:,ids,-2:])
        power = .5*np.einsum("fc,nfg,gc->n",w,m[:,ids][:,:,ids],w)
        truth = m[:,-2:,-2:].diagonal(axis1=1,axis2=2).mean(1)
        vel = truth + m[:,:2,:2].diagonal(axis1=1,axis2=2).mean(1) + m[:,:2,-2:].diagonal(axis1=1,axis2=2).sum(1)
        rows.append(d.assign(arm=arm,fold=fold,truth=truth,velocity_power=vel,dot=dot,power=power,gain=2*dot-power))
    return pd.concat(rows,ignore_index=True)


def score(rows,stats):
    regimes = sorted(rows[rows.role=="fit"].condition.unique())
    out,weights = [],[]
    for (span,window),group in rows.groupby(["span","window"]):
        for fold in range(6):
            held = regimes[fold::5] if fold<5 else []
            train = group[(group.role=="fit")&~group.condition.isin(held)]
            test = group[(group.role=="fit")&group.condition.isin(held)] if fold<5 else group[group.role=="dev"]
            mass = 1/(train.groupby("file").file.transform("size")*
                      train.groupby("condition").file.transform("nunique")*train.condition.nunique())
            matrix = np.einsum("i,ijk->jk",mass.to_numpy(),stats[train.index])
            models = fit(matrix)
            out.append(apply(test,stats[test.index],models,fold))
            for arm,(ids,w) in models.items():
                weights.append(dict(seed=int(train.seed.iloc[0]),span=int(span),window=int(window),
                                    held_Re=held,arm=arm,ids=ids,weights=w.tolist()))
    return pd.concat(out,ignore_index=True),weights


def summarize(d):
    keys = ["role","seed","span","window","arm"]
    cols = ["truth","velocity_power","gain","dot","power"]
    re = d.groupby(keys+["condition","file"])[cols].mean().groupby(keys+["condition"]).mean()
    macro = re.groupby(keys).mean().assign(condition="equal_Re").set_index("condition",append=True)
    s = pd.concat([re,macro]).reset_index()
    s["drift_gain_pct"] = 100*s.gain/s.truth
    s["cosine"] = s["dot"]/np.sqrt(s.power*s.truth).clip(lower=1e-20)
    return s


if __name__=="__main__":
    configure("cuda")
    model = Forecast()
    draw = IssuedDraw(model.gain.path.native.native)
    model.gain.path.native = draw
    source,dev = Episodes("dipred","fit"),Episodes("dipred","dev")
    dev_rows,dev_m = collect(model,draw,dev,"dev",42)
    scores,weights = [],[]
    for seed in (42,7):
        rows,m = collect(model,draw,source,"fit",seed)
        idx = pd.concat([rows,dev_rows.assign(seed=seed)],ignore_index=True)
        vals,fit_weights = score(idx,np.concatenate((m,dev_m)))
        scores.append(vals)
        weights.extend(fit_weights)
    d = pd.concat(scores,ignore_index=True)
    d.to_csv(ROOT/"results/full_residual_disjoint_drift_records.csv.gz",index=False)
    s = summarize(d)
    s.to_csv(ROOT/"results/full_residual_disjoint_drift_summary.csv",index=False)
    (ROOT/"weights/full_residual_disjoint_drift.json").write_text(json.dumps(weights,separators=(",",":"))+"\n")
    print(s.query('condition=="equal_Re" and ((span==10 and window==2) or (span==20 and window==4))').pivot_table(
        index=["role","seed","span","window"],columns="arm",values="drift_gain_pct").round(3).to_string(),flush=True)
