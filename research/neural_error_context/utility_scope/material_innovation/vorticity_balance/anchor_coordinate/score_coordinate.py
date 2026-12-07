"""Compare matched physical-coordinate and changing-residual training."""
import argparse

import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file, write
from analyze_alignment import render
from fit_coordinate import ARMS, OUT as FIT, ROOT, STEPS
from fit_signed_state import BASE, PURE
from run_innovations import read_json
from score_coverage import compare
from score_external import METRICS
from score_grouped import grouped_bounds
from score_signed_state import exact, signed

OUT = ROOT/"score"
CONTROLS = ("cross_residual","seen_common","fixed","no_support","history_query","zero_native",
            BASE,PURE,"ordinary_ridge","strong_state_history","native","simple_refit","strong_direct","full","empirical")
PAIRS = [("cross_common",r) for r in CONTROLS]
PAIRS.extend((("seen_common","seen_residual"),("seen_common",BASE),("fixed",BASE),
              ("cross_residual",BASE),("seen_residual",BASE),("zero_native",PURE)))
LABELS = {"native":"Native DiPred","simple_refit":"SimpleRes","ordinary_ridge":"Ordinary ridge",
          BASE:"Frozen measured mean","cross_common":"Shared physical origin","cross_residual":"Variable residual origin",
          "zero_native":"Strict history","seen_common":"Seen-auxiliary control"}


def summarize(frame, seed):
    result = []
    for step in STEPS:
        full = frame[frame.checkpoint.isin((0,step))]
        common = full[((full.rate.eq(1)&full.lead.mod(2).eq(0))|(full.rate.eq(2)&full.lead.le(10)))]
        for scope, data, variables in (("full",full,METRICS),("common",common,("mse",))):
            levels = ["panel","domain","group","file","clock","label"]
            for cohort, p in data.assign(clock=data.rate,label=data.arm).groupby("panel"):
                g = p.groupby(levels,as_index=False)[list(variables)].mean()
                names = set(g.label)
                for arm,ref in PAIRS:
                    if not {arm,ref}.issubset(names):
                        continue
                    for metric in variables:
                        interval,n = grouped_bounds(g,metric,arm,ref)
                        for t in compare(g,metric,arm,ref):
                            if t["domain"]!="macro":
                                k = t["rate"]
                                result.append(dict(seed_set=seed, panel=cohort, checkpoint=step, view=scope,
                                    arm=arm,reference=ref,metric=metric,groups=n,group_lo=interval[0,k],group_hi=interval[1,k],**t))
    return result


def main(seeds):
    out = OUT/("_".join(map(str,seeds)))
    out.mkdir(exist_ok=True,parents=True)
    physical,terms,scores,provenance = [],[],[],{}
    for seed in seeds:
        p = FIT/str(seed)
        receipt = p/"receipt.json"
        r = read_json(receipt)
        for name,h in r["products"].items():
            assert sha_file(p/name)==h
        q = pd.read_csv(p/"physical_leads.csv.gz")
        physical.append(q)
        terms.append(pd.read_csv(p/"signed_leads.csv.gz"))
        scores.extend(summarize(q,str(seed)))
        provenance[str(seed)] = sha_file(receipt)
    raw = pd.concat(physical,ignore_index=True)
    energy = pd.concat(terms,ignore_index=True)
    delta = exact(raw,energy)
    if len(seeds)>1:
        keys = ["panel","file","boundary","rate","checkpoint","lead","arm"]
        assert raw.groupby(keys).seed.nunique().eq(len(seeds)).all()
        scores.extend(summarize(raw,"all"))
    main_rows = pd.DataFrame(scores)
    main_rows.to_csv(out/"paired.csv",index=False)
    signed(energy).to_csv(out/"signed_summary.csv",index=False)
    curves = []
    for (panel,rate),g in raw[raw.checkpoint.isin((0,STEPS[-1]))].groupby(["panel","rate"]):
        n = {k:v for k,v in LABELS.items() if k in set(g.arm)}
        metrics = g[g.arm.isin(n)].groupby(["file","arm","lead"]).mse.mean().groupby(level=["arm","lead"]).mean().unstack("arm")
        assert metrics.index.tolist()==list(range(1,21))
        render(metrics,n,out/f"{panel}_rate{rate}")
        curves.append(metrics.reset_index().assign(panel=panel,rate=rate))
    pd.concat(curves,ignore_index=True).to_csv(out/"curves.csv",index=False)
    pictures = list(out.glob("*.png"))
    assert len(pictures)==8 and all(Image.open(p).size==(1500,600) for p in pictures)
    write(out/"receipt.json",dict(code=sha_file(__file__),source=provenance,maximum_mse_decomposition_gap=delta,
          new_native_denoises=0,products={p.name:sha_file(p) for p in out.iterdir() if p.name!="receipt.json"}))
    print(main_rows.query("rate==0 & view=='full' & metric=='mse'")[["seed_set","panel","checkpoint","arm","reference",
          "effect_pct","group_lo","group_hi","candidate_mse","reference_mse"]].round(7).to_string(index=False),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds",nargs="+",type=int,default=[42])
    main(parser.parse_args().seeds)
