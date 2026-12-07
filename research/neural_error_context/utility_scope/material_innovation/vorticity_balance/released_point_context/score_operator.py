"""Compare learned local responses with the frozen publication model and matched controls."""
import argparse

import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file, write
from analyze_alignment import render
from fit_operator import ARMS, CENTER, DIFFERENCE, HISTORY, OUT as FIT, ROOT, STEPS
from score_components import PREVIOUS, checked, views
from score_coverage import compare
from score_external import METRICS
from score_grouped import grouped_bounds
from score_signed_state import exact, signed

NAMES = {CENTER:"Released full-band average",HISTORY:"Released history average","native":"Native DiPred",
         "solve_aligned":"Matched local solve","moment_aligned":"Observed error moment",
         "solve_mismatch":"Misaligned local solve","solve_blank":"Direct without support",
         "simple_refit":"SimpleRes","global_scale":"Prior source calibration"}
REF = (CENTER,HISTORY,"simple_refit","native","strong_direct","ordinary_ridge","empirical","global_scale")
PAIRS = [("solve_aligned",r) for r in (*ARMS[1:],*REF)]
PAIRS.extend((a,r) for a in ARMS[1:] for r in (CENTER,HISTORY))


def main(seed,difference=False):
    saved = (DIFFERENCE if difference else FIT)/str(seed)
    raw = checked(saved,"physical_leads.csv.gz")
    terms = checked(saved,"signed_leads.csv.gz")
    previous = PREVIOUS/str(seed)
    prior = checked(previous,"physical_leads.csv.gz")
    key = ["file","boundary","rate","lead","arm"]
    names = (CENTER,HISTORY,"native","simple_refit")
    row = raw[raw.arm.isin(names) & raw.checkpoint.eq(0)]
    pin = prior[prior.arm.isin(names) & prior.checkpoint.eq(0)]
    check = row.merge(pin,on=key,validate="one_to_one")
    gap = float((check.mse_x-check.mse_y).abs().max())
    assert len(check)==len(row)==64*20*len(names) and gap<1e-8
    scale = prior[prior.arm.eq("global_scale") & prior.checkpoint.eq(600)]
    assert len(scale)==64*20
    data = pd.concat((raw,scale.assign(checkpoint=0)),ignore_index=True)
    pairs = PAIRS
    if difference:
        free = checked(FIT/str(seed),"physical_leads.csv.gz")
        extra = free[free.arm.isin(("solve_aligned","solve_blank"))].copy()
        extra["arm"] = extra.arm.map({"solve_aligned":"free_aligned","solve_blank":"free_blank"})
        data = pd.concat((data,extra),ignore_index=True)
        pairs = [(a,b) for a,b in pairs if "solve_blank" not in (a,b)]
        pairs += [("solve_aligned",k) for k in ("free_aligned","free_blank")]
    dest = (DIFFERENCE if difference else ROOT)/"score"/str(seed)
    dest.mkdir(exist_ok=True,parents=True)
    reports = []
    for view,frame,metrics in views(data):
        for step in STEPS:
            subset = frame[frame.checkpoint.isin((0,step))]
            q = subset.assign(clock=subset.rate,label=subset.arm).groupby(
                ["domain","group","file","clock","label"],as_index=False)[list(metrics)].mean()
            for a,b in pairs:
                for m in metrics:
                    bounds,n = grouped_bounds(q,m,a,b)
                    for r in compare(q,m,a,b):
                        if r["domain"]!="macro":
                            rate = r["rate"]
                            reports.append(dict(view=view,checkpoint=step,arm=a,reference=b,metric=m,groups=n,
                                group_lo=bounds[0,rate],group_hi=bounds[1,rate],**r))
    p = pd.DataFrame(reports)
    p.to_csv(dest/"paired.csv",index=False)
    signed(terms).to_csv(dest/"signed_summary.csv",index=False)
    data.groupby(["file","group","rate","arm","checkpoint"],as_index=False)[[*METRICS,"fluctuation","fluct_corr"]
        ].mean().to_csv(dest/"file_scores.csv",index=False)
    plots = []
    for rate,part in data[data.arm.isin(NAMES)&data.checkpoint.isin((0,STEPS[-1]))].groupby("rate"):
        values = part.groupby(["file","arm","lead"]).mse.mean().groupby(level=["arm","lead"]).mean().unstack("arm")
        assert values.index.tolist()==list(range(1,21))
        render(values,{k:v for k,v in NAMES.items() if k in values},dest/f"point_rate{rate}")
        plots.append(values.reset_index().assign(rate=rate))
    pd.concat(plots,ignore_index=True).to_csv(dest/"curves.csv",index=False)
    imgs = list(dest.glob("*.png"))
    assert len(imgs)==4 and all(Image.open(path).size==(1500,600) for path in imgs)
    checks = dict(release_parity=gap,error_decomposition=exact(raw,terms))
    write(dest/"receipt.json",dict(code=sha_file(__file__),fit=sha_file(saved/"receipt.json"),checks=checks,
          prior_calibration=sha_file(previous/"receipt.json"),new_native_denoises=0,new_confirmation_opened=0,
          products={f.name:sha_file(f) for f in dest.iterdir() if f.name!="receipt.json"}))
    cols = ["rate","arm","reference","effect_pct","file_lo","file_hi","candidate_mse","reference_mse"]
    print(p.query("view=='full' & metric=='mse' & checkpoint==480")[cols].round(7).to_string(index=False),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed",type=int,default=42)
    cli.add_argument("--difference",action="store_true")
    args = cli.parse_args()
    main(args.seed,args.difference)
