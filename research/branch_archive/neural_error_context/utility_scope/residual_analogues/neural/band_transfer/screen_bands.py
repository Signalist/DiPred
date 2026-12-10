"""Evaluate band-specific true future error directions at held-file physical targets."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired, render
from band_basis import BANDS, audit, bands, demean, dot, energy, join, norm, tile, unit
from band_readout import ARMS, BASE, DIMENSIONS, apply, coefficients, design, sufficient, supply
from episode_data import Support
from fit_material import set_device
from kinematics_data import digest
from measured_overlap import IDENT, place
from physical_metrics import rows
from projected_phase import short_issues
from revision_data import load_roles
from revision_refs import compare_simple

HERE = Path(__file__).resolve().parent
OUT = HERE / "screen"
ROLES = ("fit", "source_selection")
REFS = (BASE, "native", "ordinary_logit", "strong_state_history", "empirical", "linear", "strong_direct", "ordinary_ridge")
MODELS = (*ARMS, "native_shared")
LABELS = dict(native="Native DiPred", simple_refit="Frozen SimpleRes", ordinary_logit="Ordinary combination",
              native_signed="Signed bands", history_signed="History query", matched_motion="Matched motion",
              mispaired_time="Mistimed support", misplaced_value="Misplaced support", native_shared="Bands share weights")


def batches(indices):
    return [indices[i:i+6] for i in range(0,len(indices),6)]


def fit(data, index):
    grams = {(arm,band): None for arm in ARMS for band in range(len(BANDS))}
    for subset in batches(np.flatnonzero(index.role.eq("fit").to_numpy())):
        obs = {k: v[subset] for k,v in data.items() if k!="y"}
        roots = supply(obs)
        residual = bands(data["y"][subset]-obs[BASE])
        for band, true in enumerate(residual):
            truth = tile(true)
            for arm in ARMS:
                x = design(roots,band,arm)
                assert x.size(-1)==DIMENSIONS
                stats = sufficient(x,truth)
                previous = grams[arm,band]
                grams[arm,band] = stats if previous is None else [s+t for s,t in zip(previous,stats)]
    solved = {arm:[coefficients(grams[arm,i]) for i in range(len(BANDS))] for arm in ARMS}
    shared = [sum(v) for v in zip(*(grams["native_signed",i] for i in range(len(BANDS))))]
    solved["native_shared"] = [coefficients(shared)]*len(BANDS)
    return solved


def issued(data, w):
    fields = {arm:[] for arm in MODELS}
    for subset in batches(np.arange(len(data["x"]))):
        available = {k: v[subset] for k,v in data.items() if k!="y"}
        roots = supply(available)
        points = bands(available[BASE])
        for arm in MODELS:
            key = "native_signed" if arm=="native_shared" else arm
            generated = [apply(design(roots,i,key),coeff,p) for i,(coeff,p) in enumerate(zip(w[arm],points))]
            fields[arm].append(join(generated))
    return {k:torch.cat(v) for k,v in fields.items()}


def series(e,d,dim):
    r = (e-d).transpose(1,2)
    motion = r-r.mean(1,keepdim=True)
    variance = r.square().flatten(2).sum(-1)/dim
    de_mean = motion.square().flatten(2).sum(-1)/dim
    mean = r.mean(1).square().flatten(1).sum(-1,keepdim=True)/dim
    temporal = [torch.cat(((r[:,lag:]-r[:,:-lag]).square().flatten(2).sum(-1)/dim,
                           r.new_full((len(r),lag),float("nan"))),dim=1) for lag in (1,4)]
    inner = (e*d).transpose(1,2).flatten(2).sum(-1)/dim
    power = energy(d)/dim
    return variance,de_mean,mean.expand_as(variance),*temporal,inner,power


def scored(data,index,fields):
    target = bands(data["y"]-data[BASE])
    all_fields = {k:bands(data[k]-data[BASE]) for k in REFS}
    all_fields.update({k:bands(x) for k,x in fields.items()})
    dimensions = data[BASE][0,:,0].numel()
    raw, diagnostic = [], []
    metric_names = ["mse","dynamic","mean_field","lag1","lag4","dot","power"]
    test_terms = set(ARMS)
    for scale,e in enumerate(target):
        name = BANDS[scale]
        for arm,components in all_fields.items():
            d = components[scale]
            values = torch.stack(series(e,d,dimensions),dim=-1).cpu().numpy()
            for lead in range(e.size(2)):
                raw.append(pd.concat((index.reset_index(drop=True),pd.DataFrame(values[:,lead],columns=metric_names)),axis=1)
                           .assign(band=name,arm=arm,lead=lead+1))
        e0 = demean(tile(e))
        directions = {arm:demean(tile(all_fields[arm][scale])) for arm in ARMS}
        level = [norm(directions[arm]) for arm in ARMS]
        floor = torch.stack(level).amin(0)
        for arm in (*ARMS,BASE):
            if arm==BASE:
                variants = dict(legal=torch.zeros_like(e0))
            else:
                original = directions[arm]
                aligned = unit(original)*floor
                truth_inner = dot(e0,aligned)
                sign = torch.where(truth_inner<0,-1.,1.)
                scale_fit = (dot(e0,original)/dot(original,original).clamp_min(1e-16)).clamp(0,2)
                variants = dict(legal=original, equal_energy=aligned,
                                oracle_sign=aligned*sign, oracle_amplitude=original*scale_fit)
                assert float((norm(aligned)-floor).abs().max()) < 2e-6
            for mode,v in variants.items():
                err = (e0-v).square().flatten(2).sum(-1).mean(1)/dimensions
                vals = torch.stack((err,(e0*v).flatten(2).sum(-1).mean(1)/dimensions,
                                    v.square().flatten(2).sum(-1).mean(1)/dimensions),dim=-1).cpu().numpy()
                diagnostic.append(pd.concat((index.reset_index(drop=True),pd.DataFrame(vals,columns=["mse","dot","power"])),axis=1)
                                  .assign(band=name,arm=arm,mode=mode))
    for arm in (*REFS,*MODELS):
        p = data[arm] if arm in REFS else data[BASE]+fields[arm]
        exact = (p-data["y"]).square().mean((1,3,4))
        from_bands = sum(series(a,b,dimensions)[0] for a,b in zip(target,all_fields[arm]))
        assert torch.allclose(exact,from_bands,rtol=1e-6,atol=2e-9)
    return pd.concat(raw,ignore_index=True),pd.concat(diagnostic,ignore_index=True)


def shared_target(data,index,fields):
    records, frames = [],0
    for role,table in index.groupby("role"):
        bucket = table.pivot(index="file",columns="shift",values="row")
        for step in (4,8):
            a,b = (bucket[q].to_numpy(dtype=np.int64) for q in (0,step))
            meta = place(index,bucket,a,b,role,step)
            first, last = slice(step,None), slice(None,20-step)
            truth = data["y"][b,:,last]
            assert torch.equal(truth,data["y"][a,:,first])
            frames += len(meta)*(20-step)
            old, new = data[BASE][a,:,first],data[BASE][b,:,last]
            r0,r1,r = (tuple(demean(tile(z)) for z in bands(v)) for v in (truth-old,truth-new,new-old))
            previous = [demean(tile(v)) for v in bands(fields["native_signed"][a,:,first])]
            current = [demean(tile(v)) for v in bands(fields["native_signed"][b,:,last])]
            history = [demean(tile(v)) for v in bands(fields["history_signed"][b,:,last])]
            for i,tag in enumerate(BANDS):
                A = unit(r[i])
                def residualize(u):
                    return u-dot(u,A)*A
                ideal = residualize(r1[i])
                assert (ideal-residualize(r0[i])).abs().max() < 2e-6
                options = dict(previous=previous[i], current=current[i], history=history[i],
                               wrong_time=current[i].roll(4,dims=1),wrong_space=current[i].roll((1,1),dims=(2,3)))
                values = {arm:residualize(v) for arm,v in options.items()}
                minimum = torch.stack([norm(v) for v in values.values()]).amin(0)
                values = {a:unit(v)*minimum for a,v in values.items()}
                values["fixed"] = torch.zeros_like(ideal)
                for arm,d in values.items():
                    err = (ideal-d).square().flatten(2).sum(-1).mean(1)/4096
                    cov = (ideal*d).flatten(2).sum(-1).mean(1)/4096
                    records.append(meta[list(IDENT)].assign(band=tag,arm=arm,mse=err.cpu().numpy(),dot=cov.cpu().numpy()))
    assert frames==1288
    return pd.concat(records,ignore_index=True)


def report(raw, diagnostic, sharing):
    file_keys = ["role","domain","file","rate","arm"]
    metrics = ["mse","dynamic","mean_field","lag1","lag4","dot","power"]
    raw.to_csv(OUT/"physical_bands.csv.gz",index=False)
    diagnostic.to_csv(OUT/"direction_windows.csv.gz",index=False)
    sharing.to_csv(OUT/"shared_targets.csv.gz",index=False)
    whole = raw.groupby([*IDENT,"arm","lead"])[metrics].sum(min_count=1).reset_index()
    whole.to_csv(OUT/"whole_leads.csv.gz",index=False)
    sk = whole.assign(first=whole.mse.where(whole.lead.eq(1)),early5=whole.mse.where(whole.lead.le(5)),late5=whole.mse.where(whole.lead.ge(16)))
    whole_stats = sk.groupby(file_keys)[[*metrics,"first","early5","late5"]].mean().reset_index()
    scales = raw.groupby([*file_keys,"band"])[metrics].mean().reset_index()
    whole_stats.to_csv(OUT/"whole_files.csv",index=False)
    scales.to_csv(OUT/"band_files.csv",index=False)
    comparative = pd.concat((whole_stats.assign(band="whole"),scales),ignore_index=True)
    intervals = []
    for (role,band),g in comparative.groupby(["role","band"]):
        for ref in sorted(set(g.arm)-{"native_signed"}):
            h = g[g.arm.isin((ref,"native_signed"))]
            for metric in ("mse","dynamic","mean_field","lag1","lag4","first","early5","late5"):
                if band!="whole" and metric in ("first","early5","late5"):
                    continue
                results = paired(h,metric,"arm","native_signed",ref)
                intervals.append(dict(role=role,band=band,reference=ref,metric=metric,**results))
    pd.DataFrame(intervals).to_csv(OUT/"paired.csv",index=False)
    directional = []
    for (role,band,mode),g in diagnostic.groupby(["role","band","mode"]):
        if mode=="legal":
            comparison = g
        else:
            fixed = diagnostic[diagnostic.role.eq(role) & diagnostic.band.eq(band) & diagnostic.arm.eq(BASE)]
            comparison = pd.concat((g,fixed),ignore_index=True)
        for ref in (*[k for k in ARMS if k!="native_signed"],BASE):
            stats = paired(comparison[comparison.arm.isin((ref,"native_signed"))],"mse","arm","native_signed",ref)
            directional.append(dict(role=role,band=band,mode=mode,reference=ref,**stats))
    pd.DataFrame(directional).to_csv(OUT/"direction_paired.csv",index=False)
    shared = []
    for key,g in sharing.groupby(["role","shift","band"]):
        for ref in sorted(set(g.arm)-{"current"}):
            estimate=paired(g[g.arm.isin(("current",ref))],"mse","arm","current",ref)
            shared.append(dict(zip(("role","shift","band"),key),reference=ref,**estimate))
    pd.DataFrame(shared).to_csv(OUT/"shared_paired.csv",index=False)
    for role,g in whole.groupby("role"):
        q = g.groupby(["file","arm","lead"]).mse.mean().groupby(level=["arm","lead"]).mean().unstack(0)
        assert list(q.index)==list(range(1,21))
        render(q,LABELS,OUT/role)


@torch.inference_mode()
def main():
    set_device()
    OUT.mkdir(exist_ok=True)
    data,index,archive = load_roles(ROLES,["x","y","fforma6",*REFS])
    compare_simple(data)
    index = index.assign(row=np.arange(len(index)))
    assert index.groupby("role").file.nunique().to_dict()=={"fit":31,"source_selection":15}
    assert set(index[index.role.eq("fit")].file).isdisjoint(index[index.role.eq("source_selection")].file)
    assert index.groupby(["role","file"]).size().eq(3).all()
    checks = audit(data["x"][:3])
    data["support"] = short_issues(data["x"],Support())
    fitted = fit(data,index)
    predictions = issued(data,fitted)
    raw,direction = scored(data,index[list(IDENT)],predictions)
    equal = shared_target(data,index,predictions)
    assert len(raw)==138*(len(REFS)+len(MODELS))*20*len(BANDS)
    report(raw,direction,equal)
    receipt = dict(code=digest(Path(__file__)),features=digest(HERE/"band_readout.py"),basis=digest(HERE/"band_basis.py"),
                   archive=archive, parseval_check=checks, windows=138, fit_files=31, held_files=15,
                   band_leads=len(raw), directional_windows=len(direction), matched_targets=1288,
                   weights={arm:[[u.tolist() for u in c] for c in w] for arm,w in fitted.items()},
                   native_calls=0,independent_confirmation_opened=0)
    (OUT/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print("Reconstructed",len(raw),"actual band/lead errors and checked 1288 same physical targets",flush=True)


if __name__=="__main__":
    main()
