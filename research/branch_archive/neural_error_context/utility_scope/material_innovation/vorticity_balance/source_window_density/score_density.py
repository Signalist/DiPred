"""Score labeled-window density with original-file and acquisition-group pairing."""
import argparse

import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file, write
from analyze_alignment import render
from fit_density import DENSITIES, HEADS, OUT as FIT, REFS, ROOT, STEPS
from fit_signed_state import BASE, PURE
from run_innovations import read_json
from score_coverage import compare
from score_external import METRICS
from score_grouped import grouped_bounds
from score_signed_state import exact, signed


OUT = ROOT / "score"
MAIN = "added_fixed"
DISPLAY = dict(native="Native DiPred", simple_refit="SimpleRes", ordinary_ridge="Ordinary ridge",
               original_fixed="Original training windows", added_fixed="Additional training windows",
               added_no_support="Additional windows without hindcast", added_zero_native="Additional windows without Native")
DISPLAY.update({BASE:"Frozen measured mean", PURE:"Frozen zero-Native mean"})
PAIRS = [(f"added_{arm}",f"original_{arm}") for arm in HEADS]
PAIRS += [(f"{scope}_fixed",f"{scope}_{ref}") for scope in DENSITIES for ref in HEADS if ref!="fixed"]
PAIRS += [(MAIN,k) for k in REFS]
PAIRS += [("original_fixed",BASE),("added_no_support",BASE),("added_zero_native",PURE),("added_zero_native",BASE)]


def evaluate(raw, seed):
    out = []
    for step in STEPS:
        q = raw[raw.checkpoint.isin((0,step))]
        shared = q[(q.rate.eq(1)&q.lead.mod(2).eq(0)) | (q.rate.eq(2)&q.lead.le(10))]
        for mode, data, ms in (("full",q,METRICS),("common",shared,("mse",))):
            for panel, p in data.groupby("panel"):
                files = p.assign(clock=p.rate,label=p.arm).groupby(["domain","group","file","clock","label"],
                            as_index=False)[list(ms)].mean()
                known = set(files.label)
                for arm, ref in PAIRS:
                    if {arm,ref} <= known:
                        for metric in ms:
                            interval,groups = grouped_bounds(files,metric,arm,ref)
                            for row in compare(files,metric,arm,ref):
                                if row["domain"]!="macro":
                                    j = row["rate"]
                                    out.append(dict(seed_set=seed, panel=panel, checkpoint=step, view=mode, metric=metric,
                                        arm=arm, reference=ref, groups=groups, group_lo=interval[0,j],
                                        group_hi=interval[1,j], **row))
    return out


def main(seeds):
    dest = OUT/("_".join(map(str,seeds)))
    dest.mkdir(exist_ok=True,parents=True)
    physical, decompositions, rows, receipts = [], [], [], {}
    for seed in seeds:
        src = FIT/str(seed)
        p = src/"receipt.json"
        for k,h in read_json(p)["products"].items():
            assert sha_file(src/k)==h
        receipts[str(seed)] = sha_file(p)
        raw = pd.read_csv(src/"physical_leads.csv.gz")
        physical.append(raw)
        decompositions.append(pd.read_csv(src/"signed_leads.csv.gz"))
        rows.extend(evaluate(raw,str(seed)))
    raw = pd.concat(physical,ignore_index=True)
    terms = pd.concat(decompositions,ignore_index=True)
    gap = exact(raw,terms)
    if len(seeds)>1:
        keys = ["panel","file","boundary","rate","lead","arm","checkpoint"]
        assert raw.groupby(keys).seed.nunique().eq(len(seeds)).all()
        rows.extend(evaluate(raw,"all"))
    table = pd.DataFrame(rows)
    table.to_csv(dest/"paired.csv",index=False)
    signed(terms).to_csv(dest/"signed_summary.csv",index=False)
    values = [*METRICS,"fluctuation","fluct_corr"]
    raw.groupby(["panel","file","group","rate","seed","arm","checkpoint"])[values].mean().reset_index().to_csv(
        dest/"file_scores.csv",index=False)
    curves = []
    q = raw[raw.checkpoint.isin((0,STEPS[-1]))]
    for (panel, rate), p in q.groupby(["panel","rate"]):
        label = {k:v for k,v in DISPLAY.items() if k in set(p.arm)}
        t = p[p.arm.isin(label)].groupby(["file","arm","lead"]).mse.mean().groupby(level=["arm","lead"]).mean().unstack("arm")
        assert t.index.tolist()==list(range(1,21))
        render(t,label,dest/f"{panel}_rate{rate}")
        curves.append(t.reset_index().assign(panel=panel,rate=rate))
    pd.concat(curves,ignore_index=True).to_csv(dest/"curves.csv",index=False)
    figs = list(dest.glob("*.png"))
    assert len(figs)==8 and all(Image.open(q).size==(1500,600) for q in figs)
    write(dest/"receipt.json",dict(code=sha_file(__file__),fit=receipts,max_mse_decomposition_error=gap,
        new_native_denoises=0,new_confirmation_opened=0,products={p.name:sha_file(p) for p in dest.iterdir() if p.name!="receipt.json"}))
    cols = ["seed_set","panel","checkpoint","arm","reference","effect_pct","group_lo","group_hi","candidate_mse","reference_mse"]
    print(table.query("rate==0 & view=='full' & metric=='mse'")[cols].round(7).to_string(index=False),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds",nargs="+",type=int,default=[42])
    main(parser.parse_args().seeds)
