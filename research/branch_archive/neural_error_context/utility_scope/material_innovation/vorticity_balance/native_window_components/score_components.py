"""Score factorial query changes and saved physical velocity losses by original trajectory."""
import argparse

import numpy as np
import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file, write
from analyze_alignment import render
from fit_components import ANCHOR, ARMS, OUT as FIT, ROOT, STEPS
from score_coverage import compare
from score_external import GZIP, METRICS
from score_grouped import grouped_bounds
from score_signed_state import exact, signed
from run_innovations import read_json

OUT = ROOT/"score"
PREVIOUS = ROOT.parent/"numerical_window_density/fit"
LABELS = {ANCHOR:"Released history average", "full_ensemble":"Released full-band average",
          "native":"Native DiPred", "history_query":"History query", "native_mean":"Native window mean",
          "native_dynamic":"Native dynamics", "native_full":"Full Native query",
          "global_scale":"Prior source calibration"}
CONTRASTS = (("native_dynamic","history_query"),("native_full","native_mean"),
             ("native_mean","history_query"),("native_full","native_dynamic"),
             ("native_full","history_query"))
REFERENCES = (ANCHOR,"full_ensemble","full","global_scale","native","simple_refit","strong_direct",
              "ordinary_ridge","empirical","fforma6")
PAIRS = tuple(dict.fromkeys((*CONTRASTS,*((a,b) for a in ARMS for b in REFERENCES),
                             ("full_ensemble",ANCHOR),("full",ANCHOR),("global_scale",ANCHOR))))


def checked(folder, name):
    receipt = folder/"receipt.json"
    ref = read_json(receipt)
    assert sha_file(folder/name) == ref["products"][name]
    return pd.read_csv(folder/name)


def references(raw, inherited):
    key = ["file","boundary","rate","lead","arm"]
    accepted = ["native","simple_refit","full","full_ensemble",ANCHOR]
    a = raw[raw.arm.isin(accepted) & raw.checkpoint.eq(0)]
    b = inherited[inherited.arm.isin(accepted) & inherited.checkpoint.eq(0)]
    check = a.merge(b,on=key,validate="one_to_one")
    gap = (check.mse_x-check.mse_y).abs().max()
    assert len(check)==len(a)==64*20*len(accepted) and gap<1e-8
    scale = inherited[inherited.arm.eq("global_scale") & inherited.checkpoint.eq(600)]
    assert len(scale)==64*20
    return pd.concat((raw,scale.assign(checkpoint=0)),ignore_index=True),float(gap)


def views(raw):
    common = (raw.rate.eq(1)&raw.lead.mod(2).eq(0)) | (raw.rate.eq(2)&raw.lead.le(10))
    return (("full",raw,METRICS),("common",raw[common],("mse",)))


def paired(raw, label):
    all_results = []
    for view, frame, metrics in views(raw):
        for step in STEPS:
            p = frame[frame.checkpoint.isin((0,step))]
            g = p.assign(clock=p.rate,label=p.arm).groupby(["domain","group","file","clock","label"],
                                                          as_index=False)[list(metrics)].mean()
            for a,b in PAIRS:
                for m in metrics:
                    bounds,n = grouped_bounds(g,m,a,b)
                    for row in compare(g,m,a,b):
                        if row["domain"] == "macro":
                            continue
                        rate = row["rate"]
                        all_results.append(dict(seed_set=label,view=view,checkpoint=step,arm=a,reference=b,
                            metric=m,groups=n,group_lo=bounds[0,rate],group_hi=bounds[1,rate],**row))
    return all_results


def factorial(raw, label):
    fs, aggregate = [],[]
    for step in STEPS:
        keys = ["group","file","rate","arm"]
        current = raw[raw.arm.isin(ARMS) & raw.checkpoint.eq(step)]
        metrics = ("mse","dynamic","mean_field","lag1","lag4")
        q = current.groupby(keys)[list(metrics)].mean()
        for metric in metrics:
            p = q[metric].unstack("arm")
            h,m,d,f = (p[k] for k in ARMS)
            effects = pd.DataFrame(dict(mean_without_dynamic=h-m,mean_with_dynamic=d-f,
                   dynamic_without_mean=h-d,dynamic_with_mean=m-f,interaction=m+d-h-f))
            fs.append(effects.assign(metric=metric,checkpoint=step,seed_set=label).reset_index())
            for rate in (0,1,2):
                t = effects if rate==0 else effects.xs(rate,level="rate")
                t = t.groupby(level=["group","file"]).mean()
                for k,s in t.items():
                    rng = np.random.default_rng(72068)
                    idx = rng.integers(0,len(s),size=(10000,len(s)))
                    lo, hi = np.quantile(s.to_numpy()[idx].mean(1),[.025,.975])
                    aggregate.append(dict(seed_set=label,checkpoint=step,rate=rate,metric=metric,
                        contrast=k,delta_mse=s.mean(),file_lo=lo,file_hi=hi,files=len(s)))
    return pd.concat(fs,ignore_index=True),pd.DataFrame(aggregate)


def main(seeds):
    frames, energy, score, extras, cases = [],[],[],[],[]
    manifest,checks,past = {},{},{}
    for seed in seeds:
        src = FIT/str(seed)
        raw = checked(src,"physical_leads.csv.gz")
        terms = checked(src,"signed_leads.csv.gz")
        archive = PREVIOUS/str(seed)
        block, gap = references(raw,checked(archive,"physical_leads.csv.gz"))
        checks[str(seed)] = dict(released_risk_parity=gap,mse_decomposition=exact(raw,terms))
        manifest[str(seed)] = sha_file(src/"receipt.json")
        past[str(seed)] = sha_file(archive/"receipt.json")
        energy.append(terms)
        frames.append(block)
        score.extend(paired(block,str(seed)))
        t,z = factorial(block,str(seed))
        cases.append(t)
        extras.append(z)
    frame = pd.concat(frames,ignore_index=True)
    if len(seeds)>1:
        score.extend(paired(frame,"all"))
        t,z = factorial(frame,"all")
        cases.append(t)
        extras.append(z)
    dest = OUT/("_".join(map(str,seeds)))
    dest.mkdir(exist_ok=True,parents=True)
    table = pd.DataFrame(score)
    table.to_csv(dest/"paired.csv",index=False)
    pd.concat(cases,ignore_index=True).to_csv(dest/"file_factorial.csv",index=False)
    pd.concat(extras,ignore_index=True).to_csv(dest/"factorial.csv",index=False)
    signed(pd.concat(energy,ignore_index=True)).to_csv(dest/"signed_summary.csv",index=False)
    filekeys = ["file","group","rate","arm","seed","checkpoint"]
    frame.groupby(filekeys,as_index=False)[[*METRICS,"fluctuation","fluct_corr"]].mean().to_csv(dest/"file_scores.csv",index=False)
    common = views(frame)[1][1].copy()
    common["common_lead"] = np.where(common.rate.eq(1),common.lead//2,common.lead)
    assert common.groupby(["file","boundary","arm","seed","checkpoint","common_lead"]).rate.nunique().eq(2).all()
    common.to_csv(dest/"common_leads.csv.gz",index=False,compression=GZIP)
    curves = []
    focus = frame[frame.arm.isin(LABELS) & frame.checkpoint.isin((0,STEPS[-1]))]
    for rate,p in focus.groupby("rate"):
        v = p.groupby(["file","arm","lead"]).mse.mean().groupby(level=["arm","lead"]).mean().unstack("arm")
        assert v.index.tolist()==list(range(1,21))
        curves.append(v.reset_index().assign(rate=rate))
        render(v,LABELS,dest/f"components_rate{rate}")
    pd.concat(curves,ignore_index=True).to_csv(dest/"curves.csv",index=False)
    charts = list(dest.glob("*.png"))
    assert len(charts)==4 and all(Image.open(p).size==(1500,600) for p in charts)
    write(dest/"receipt.json",dict(code=sha_file(__file__),fits=manifest,prior_comparator=past,
        checks=checks,new_native_denoises=0,new_confirmation_opened=0,
        products={p.name:sha_file(p) for p in dest.iterdir() if p.name!="receipt.json"}))
    show = ["seed_set","rate","arm","reference","effect_pct","file_lo","file_hi","candidate_mse","reference_mse"]
    chosen = table[table.view.eq("full") & table.metric.eq("mse") & table.checkpoint.eq(STEPS[-1])]
    print(chosen[show].round(7).to_string(index=False),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds",type=int,nargs="+",default=[42])
    main(parser.parse_args().seeds)
