"""Pair support controls by original, including a strict-Native factorial."""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file, write
from analyze_alignment import render
from fit_measured_scope import OUT as BASE, SEEDS, STEPS
from fit_strict_support import CONTROLS, ISOLATED, OUT as FIT
from physical_scores import fit_scores
from score_components import checked

ROOT = Path(__file__).resolve().parent
FULL = dict(strict_signed="expanded_signed", strict_blank="expanded_blank",
            strict_motion="expanded_motion", strict_mispaired="expanded_mispaired",
            strict_absolute="expanded_absolute")
NAMES = {"native":"Native DiPred","simple_refit":"SimpleRes","expanded_signed":"Native-aware signed",
         "expanded_motion":"Native-aware motion","strict_signed":"Strict-history signed",
         "strict_motion":"Strict-history motion","strict_blank":"Strict-history masked"}


def intervals(t):
    rng = np.random.default_rng(82169)
    frame = t.reset_index()
    vals = []
    for name in ("file", "group"):
        part = frame.groupby(name).gain.agg(["sum","size"]).to_numpy()
        ids = rng.integers(0, len(part), (8000,len(part)))
        resampled = part[ids].sum(axis=1)
        vals.extend(np.quantile(resampled[:,0]/resampled[:,1], [.025,.975]))
    return vals


def factorial(frame):
    full = frame[frame.arm.isin((*FULL, *FULL.values()))]
    pooled = full.groupby(["scope","checkpoint","group","file","rate","boundary","arm"]).mse.mean().unstack("arm")
    out, raw = [], []
    for a in CONTROLS:
        strict = 100*(1-pooled.strict_signed/pooled[a])
        full = 100*(1-pooled.expanded_signed/pooled[FULL[a]])
        raw.append((full-strict).rename("gain").reset_index().assign(control=a))
    windows = pd.concat(raw,ignore_index=True)
    for (scope,step,control), t in windows.groupby(["scope","checkpoint","control"]):
        early = t.boundary.min()
        latest = t.boundary.max()
        for rate in (0,1,2):
            u = t if rate==0 else t[t.rate.eq(rate)]
            for boundary in (0,early,latest):
                s = u if boundary==0 else u[u.boundary.eq(boundary)]
                per_original = s.groupby(["group","file"]).gain.mean().to_frame()
                file_lo,file_hi,group_lo,group_hi = intervals(per_original)
                out.append(dict(scope=scope,checkpoint=step,control=control,rate=rate,boundary=boundary,
                                interaction_pp=per_original.gain.mean(),file_lo=file_lo,file_hi=file_hi,
                                group_lo=group_lo,group_hi=group_hi,files=len(per_original)))
    return windows, pd.DataFrame(out)


def alignment(trace):
    keys = ["scope","split","fold","seed","arm","checkpoint","group","file","boundary","rate"]
    bands = {"full": trace, "first":trace[trace.lead.eq(1)],"early5":trace[trace.lead.le(5)],
             "late5":trace[trace.lead.ge(16)]}
    out = []
    for label, part in bands.items():
        q = part.groupby(keys,as_index=False)[["base_mse","twice_alignment","increment_energy","improvement"]].mean()
        for rate in (0,1,2):
            r = q if rate==0 else q[q.rate.eq(rate)]
            cols = ["base_mse","twice_alignment","increment_energy","improvement"]
            ledger = r.groupby(keys[:2]+["arm","checkpoint","group","file"])[cols].mean().reset_index()
            s = ledger.groupby(keys[:2]+["arm","checkpoint"])[cols].mean().reset_index()
            for col in cols[1:]:
                s[col+"_percent"] = 100*s[col]/s.base_mse
            out.append(s.assign(rate=rate,segment=label))
    return pd.concat(out,ignore_index=True)


def main():
    frames, details, native, bindings = [], [], [], {}
    for seed in SEEDS:
        base, part = BASE/str(seed), FIT/str(seed)
        frames.append(checked(part,"physical_leads.csv.gz"))
        details.append(checked(part,"alignment.csv.gz"))
        native.append(checked(base,"physical_leads.csv.gz"))
        for root in (base,part):
            bindings[f"{root.parent.name}/{seed}"] = sha_file(root/"receipt.json")
    r = pd.concat(frames+native,ignore_index=True)
    p = r.groupby(["scope","arm","checkpoint","seed"]).size()
    assert p.xs("strict_blank",level="arm").equals(p.xs("strict_signed",level="arm"))
    pairs = [("strict_signed",ref) for ref in (*CONTROLS,"strict_blank",*ISOLATED)]
    pairs += [("expanded_signed", FULL[ref]) for ref in (*CONTROLS,"strict_blank")]
    pairs += [(a,"strict_blank") for a in CONTROLS]
    names = {**NAMES, "strict_absolute":"Strict-history absolute","strict_mispaired":"Strict-history mispaired"}
    out = ROOT/"strict_score"
    out.mkdir(exist_ok=True)
    table = fit_scores(r,pairs,STEPS)
    table.to_csv(out/"paired.csv",index=False)
    phases = []
    for boundary in sorted(r.boundary.unique()):
        phases.append(fit_scores(r[r.boundary.eq(boundary)],pairs,STEPS).assign(boundary=boundary))
    pd.concat(phases,ignore_index=True).to_csv(out/"early_late.csv",index=False)
    windows, effect = factorial(r)
    windows.to_csv(out/"factorial_windows.csv",index=False)
    effect.to_csv(out/"factorial.csv",index=False)
    alignment(pd.concat(details,ignore_index=True)).to_csv(out/"alignment.csv",index=False)
    leads = []
    selected = r[r.arm.isin(names) & r.checkpoint.isin((0,STEPS[-1]))]
    for (scope,rate), group in selected.groupby(["scope","rate"]):
        q = group.groupby(["file","lead","arm"]).mse.mean().groupby(level=["lead","arm"]).mean().unstack("arm")
        assert q.index.tolist()==list(range(1,21))
        render(q,names,out/f"{scope}_{rate}")
        leads.append(q.reset_index().assign(scope=scope,rate=rate))
    pd.concat(leads,ignore_index=True).to_csv(out/"curves.csv",index=False)
    images = list(out.glob("*.png"))
    assert len(images)==8 and all(Image.open(f).size==(1500,600) for f in images)
    write(out/"receipt.json",dict(code=sha_file(__file__),fits=bindings,new_native_denoises=0,
          new_confirmation_opened=0,products={p.name:sha_file(p) for p in out.iterdir() if p.name!="receipt.json"}))
    print(table.query("view=='full'&rate==0&checkpoint==480&metric=='mse'")[
        ["scope","arm","reference","effect_pct","file_lo","file_hi","group_lo","group_hi"]].round(5).to_string(index=False))


if __name__ == "__main__":
    main()
