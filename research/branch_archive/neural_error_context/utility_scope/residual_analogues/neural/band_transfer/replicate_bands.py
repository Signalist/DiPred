"""Compare direct and signed band screens with original-file matched fitting mass."""

import json

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired, render
from band_basis import BANDS, bands, dot, join, tile, untile
from band_readout import ARMS, BASE, apply, coefficients, design, sufficient, supply
from episode_data import Support
from fit_material import METRICS, REFERENCES, banks, set_device
from kinematics_data import digest
from measured_attention import ID, choose
from physical_metrics import rows
from projected_phase import short_issues
from revision_data import load_roles
from revision_refs import compare_simple
from screen_bands import HERE, LABELS, REFS, batches

OUT = HERE / "expanded"
FITTED = (*ARMS, "core_direct", "native_shared")
EXTRA = ("linear", "strong_direct", "ordinary_ridge")


def direct_fields(bank):
    x = bank["x"]
    p = bank[BASE]
    q = bank["empirical"]
    lag = p-torch.cat((x[:,:,-4:],p[:,:,:-4]),dim=2)
    immediate = q-torch.cat((x[:,:,-1:],q[:,:,:-1]),dim=2)
    return [bands(v) for v in (q-p,immediate,p-x.mean(2,keepdim=True),lag)]


def organize(bank):
    observed = {k:v for k,v in bank.items() if k!="y"}
    return supply(observed),direct_fields(observed)


def make_features(organized, band, arm):
    general, direct = organized
    if arm=="core_direct":
        fields = [tile(v[band]) for v in (*general[0],*direct)]
        return torch.stack(fields,dim=-1)
    return design(general,band,"native_signed" if arm=="native_shared" else arm)


def estimate(bank, index):
    accum = {(a,b):None for a in FITTED[:-1] for b in range(len(BANDS))}
    proportions = index.file.map(index.file.value_counts()).to_numpy()**(-.5)
    for ix in batches(np.arange(len(index))):
        piece = {k:v[ix] for k,v in bank.items()}
        source = organize(piece)
        e = bands(piece["y"]-piece[BASE])
        assign = piece[BASE].new_tensor(proportions[ix])
        for band,true in enumerate(e):
            wanted = tile(true)*assign[:,None,None,None,None]
            for arm in FITTED[:-1]:
                phi = make_features(source,band,arm)*assign[:,None,None,None,None,None]
                sums = sufficient(phi,wanted)
                before = accum[arm,band]
                accum[arm,band] = sums if before is None else [v+w for v,w in zip(before,sums)]
    choice = {a:[coefficients(accum[a,b]) for b in range(len(BANDS))] for a in FITTED[:-1]}
    choice["native_shared"] = [coefficients([sum(q) for q in zip(*(accum["native_signed",i] for i in range(len(BANDS))))])]*4
    return choice


def predict(known, models):
    fields = {arm:[] for arm in models}
    for ix in batches(np.arange(len(known["x"]))):
        sample = {k:v[ix] for k,v in known.items()}
        data = organize(sample)
        target = bands(sample[BASE])
        for arm,w in models.items():
            parts = [apply(make_features(data,i,arm),c,template) for i,(c,template) in enumerate(zip(w,target))]
            fields[arm].append(join(parts))
    return {k:torch.cat(v) for k,v in fields.items()}


def projection(increment, direction):
    parallel, perpendicular = [], []
    for raw,ref in zip(bands(increment),bands(direction)):
        u,w = tile(raw).double(),tile(ref).double()
        num = dot(u,w).sum(1,keepdim=True)
        denom = dot(w,w).sum(1,keepdim=True).clamp_min(1e-16)
        z = w*(num/denom)
        ratio = dot(z,u-z).sum(1).abs() / dot(u,u).sum(1).clamp_min(1e-12)
        assert float(ratio.max()) < 1e-10
        parallel.append(untile(z.to(raw),raw))
        perpendicular.append(untile((u-z).to(raw),raw))
    return join(parallel),join(perpendicular)


def score(data,index,choices,registry):
    p,y = data[BASE],data["y"]
    issue = {k:p+v for k,v in predict({k:v for k,v in data.items() if k!="y"},choices).items()}
    output = dict(issue, **{k:data[k] for k in registry})
    raw, accounting = [],[]
    metadata = index[[*ID,"shift"]].to_dict("records")
    for arm,z in output.items():
        raw.extend(rows(metadata,arm,z,y,p))
    for arm in ("native_signed","core_direct","history_signed"):
        whole = issue[arm]-p
        par,perp = projection(whole,data["ordinary_logit"]-p)
        err = y-p
        def utility(v):
            return (2*err*v-v.square()).flatten(1).mean(1)
        total = utility(whole)
        u_par,u_perp = (utility(v) for v in (par,perp))
        assert torch.allclose(total,u_par+u_perp,rtol=1e-5,atol=5e-10)
        values = torch.stack((total,u_par,u_perp,whole.square().flatten(1).mean(1),
                              par.square().flatten(1).mean(1),perp.square().flatten(1).mean(1)),dim=-1).cpu().numpy()
        names = ["gain_mse","gain_parallel","gain_perpendicular","energy","energy_parallel","energy_perpendicular"]
        accounting.append(pd.concat((index[[*ID,"shift"]].reset_index(drop=True),pd.DataFrame(values,columns=names)),axis=1).assign(arm=arm))
    return pd.DataFrame(raw),pd.concat(accounting,ignore_index=True)


def report(raw, attributable):
    assert not raw.duplicated([*ID,"shift","fit","arm","lead"]).any()
    assert raw.groupby([*ID,"shift","fit","arm"]).lead.nunique().eq(20).all()
    raw.to_csv(OUT/"physical_leads.csv.gz",index=False)
    attributable.to_csv(OUT/"decomposition_windows.csv",index=False)
    t=raw.assign(first=raw.mse.where(raw.lead.eq(1)),early5=raw.mse.where(raw.lead.le(5)),late5=raw.mse.where(raw.lead.ge(16)))
    keys=["fit","panel","stratum","role","domain","file","rate","arm"]
    f=t.groupby(keys)[list(METRICS)].mean().reset_index()
    f.to_csv(OUT/"physical_files.csv",index=False)
    options=[]
    for ident,g in f.groupby(keys[:3]):
        for arm in ("native_signed","core_direct","history_signed"):
            for ref in sorted(set(g.arm)-{arm}):
                for metric in METRICS[:8]:
                    pair=paired(g[g.arm.isin((arm,ref))],metric,"arm",arm,ref)
                    options.append(dict(zip(keys[:3],ident),arm=arm,ref=ref,metric=metric,**pair))
    pd.DataFrame(options).to_csv(OUT/"paired.csv",index=False)
    curve=t.groupby([*keys,"lead"]).mse.mean().groupby(level=[*keys[:3],"arm","lead"]).mean().reset_index()
    curve.to_csv(OUT/"curves.csv",index=False)
    for (name,panel,stratum),g in curve.groupby(keys[:3]):
        if name!="registry":
            continue
        m = g.pivot(index="lead",columns="arm",values="mse")
        render(m,dict(LABELS,core_direct="Direct field readout"),OUT/f"{panel}_{stratum}")


@torch.inference_mode()
def main():
    set_device()
    OUT.mkdir(exist_ok=True)
    pack, labels, registered = banks()
    train, index = choose(pack,labels,"fit")
    develop, check = choose(pack,labels,"development")
    rolled, other, archive = load_roles(("fit","source_selection"),["x","y",*REFERENCES,*EXTRA])
    compare_simple(rolled)
    rolled["support"]=short_issues(rolled["x"],Support())
    is_held = other.role.eq("source_selection").to_numpy()
    three_train = {k:v[~is_held] for k,v in rolled.items()}
    three_hold = {k:v[is_held] for k,v in rolled.items()}
    assert set(index.file)==set(other.loc[~is_held,"file"])
    assert set(check.file)==set(other.loc[is_held,"file"]) and set(index.file).isdisjoint(check.file)
    fits, scored, amounts = {},[],[]
    for name,bank,meta in (("three_starts",three_train,other.loc[~is_held]),("registry",train,index)):
        fitted=estimate(bank,meta)
        print("Fitted",name,len(meta),"actual training windows",flush=True)
        for eval_bank,eval_set,bench in ((develop,check.assign(shift=-1),REFERENCES),
                                        (three_hold,other.loc[is_held].assign(panel="staggered",stratum="all"),(*REFERENCES,*EXTRA))):
            raw,accounting=score(eval_bank,eval_set,fitted,bench)
            scored.append(raw.assign(fit=name))
            amounts.append(accounting.assign(fit=name))
        fits[name] = dict(train_windows=len(meta),originals=meta.file.nunique(),
                          parameters={a:[[v.tolist() for v in w] for w in bb] for a,bb in fitted.items()})
    all_scores=pd.concat(scored,ignore_index=True)
    report(all_scores,pd.concat(amounts,ignore_index=True))
    lock = dict(code=digest(HERE/"replicate_bands.py"), bases=digest(HERE/"band_basis.py"),
                features=digest(HERE/"band_readout.py"), registered=registered,archive=archive,
                fits=fits,held_original_files=check.file.nunique(),real_future_leads=len(all_scores),
                independent_confirmation_opened=0,native_calls=0)
    (OUT/"receipt.json").write_text(json.dumps(lock,indent=2)+"\n")
    print("Scored",len(all_scores),"actual 20-frame lead errors",flush=True)


if __name__=="__main__":
    main()
