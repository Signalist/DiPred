"""Score full and common-clock numerical cylinder risks by original trajectory."""
import argparse

import numpy as np
import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file, write
from analyze_alignment import render
from fit_numerical import ARMS, CALIBRATED, OUT as FIT, ROOT, SNAPSHOTS
from run_innovations import read_json
from score_coverage import compare
from score_external import GZIP, METRICS
from score_grouped import grouped_bounds
from score_signed_state import exact, signed


OUT = ROOT/"score"
OLDER = ROOT.parent/"cross_cadence_state/score"
PAIRS = [("six_recurrent",r) for r in ("full","six_parallel","six_signed","six_history_query",
         "strict_full","full_ensemble","strict_full_ensemble","six_pure_recurrent","six_pure_parallel","native","simple_refit","ordinary_ridge","empirical","fforma6",
         "motion_fit_clock","motion_parallel",*CALIBRATED)]
PAIRS += [(a,b) for a,b in (("six_parallel","two_parallel"),("six_parallel","full"),
          ("six_pure_recurrent","six_pure_parallel"),("six_pure_parallel","strict_full"),
          ("six_pure_recurrent","strict_full"),("six_history_query","six_pure_recurrent"),
          ("six_signed","full"),("full","strict_full"),("full","fit_blend"),
          ("motion_fit_clock","motion_parallel"),("motion_fit_clock","full"),("motion_fit_clock","full_ensemble"))]
PAIRS += [(a,r) for a in CALIBRATED for r in ("six_parallel","two_parallel","full")]
LABELS = {"native":"Native DiPred","full":"Released full band","strict_full":"Released history",
          "six_parallel":"Six-window parallel","six_recurrent":"Six-window recurrent","global_scale":"Calibrated two-window",
          "six_pure_parallel":"Six-window history","motion_fit_clock":"Prior recurrent"}


def check_legacy(raw, seed):
    receipt = read_json(OLDER/"receipt.json")
    f = OLDER/"physical_leads.csv.gz"
    assert sha_file(f)==receipt["products"][f.name]
    refs = ["motion_fit_clock","motion_parallel","motion_history_query","motion_zero_native","native"]
    key = ["file","boundary","rate","lead","arm"]
    p = pd.read_csv(f,usecols=[*key,"mse","modality","seed"])
    p = p[p.modality.eq("numerical")&p.seed.eq(seed)&p.arm.isin(refs)]
    current = raw[raw.checkpoint.eq(0)&raw.arm.isin(refs)]
    merged = current.merge(p,on=key,validate="one_to_one")
    gap = (merged.mse_x-merged.mse_y).abs().max()
    assert len(merged)==len(current)==64*20*len(refs) and gap<1e-8
    return float(gap)


def paired(raw, setting):
    result = []
    same = raw[(raw.rate.eq(1)&raw.lead.mod(2).eq(0)) | (raw.rate.eq(2)&raw.lead.le(10))]
    for step in SNAPSHOTS:
        for view,data,ms in (("full",raw,METRICS),("common",same,("mse",))):
            p = data[data.checkpoint.isin((0,step))]
            g = p.assign(clock=p.rate,label=p.arm).groupby(["domain","group","file","clock","label"],
                                                            as_index=False)[list(ms)].mean()
            names = set(g.label)
            for a,b in PAIRS:
                if not {a,b} <= names:
                    continue
                for m in ms:
                    bounds,c = grouped_bounds(g,m,a,b)
                    for row in compare(g,m,a,b):
                        k = row["rate"]
                        if row["domain"]!="macro":
                            result.append(dict(seed_set=setting,view=view,checkpoint=step,arm=a,reference=b,metric=m,
                                               groups=c,group_lo=bounds[0,k],group_hi=bounds[1,k],**row))
    return result


def main(seeds):
    results, moments, reports = [],[],[]
    hashes,gaps = {},{}
    for seed in seeds:
        folder = FIT/str(seed)
        p = folder/"receipt.json"
        rec = read_json(p)
        assert all(sha_file(folder/k)==h for k,h in rec["products"].items())
        raw = pd.read_csv(folder/"physical_leads.csv.gz")
        energy = pd.read_csv(folder/"signed_leads.csv.gz")
        gaps[str(seed)] = dict(previous_legacy=check_legacy(raw,seed),decomposition=exact(raw,energy))
        hashes[str(seed)] = sha_file(p)
        results.append(raw)
        moments.append(energy)
        reports.extend(paired(raw,str(seed)))
    raw = pd.concat(results,ignore_index=True)
    plot_data = raw
    if len(seeds)>1:
        common = raw.groupby(["arm","checkpoint","file","boundary","rate","lead"]).seed.transform("nunique")
        plot_data = raw[common.eq(len(seeds))]
        reports.extend(paired(plot_data,"all"))
    dest = OUT/("_".join(map(str,seeds)))
    dest.mkdir(exist_ok=True,parents=True)
    table = pd.DataFrame(reports)
    table.to_csv(dest/"paired.csv",index=False)
    signed(pd.concat(moments,ignore_index=True)).to_csv(dest/"signed_summary.csv",index=False)
    values = [*METRICS,"fluctuation","fluct_corr"]
    combos = ["file","group","rate","arm","seed","checkpoint"]
    raw.groupby(combos,as_index=False)[values].mean().to_csv(dest/"file_scores.csv",index=False)
    clock = raw[(raw.rate.eq(1)&raw.lead.mod(2).eq(0)) | (raw.rate.eq(2)&raw.lead.le(10))].copy()
    clock["physical_lead"] = np.where(clock.rate.eq(1),clock.lead//2,clock.lead)
    assert clock.groupby(["file","boundary","arm","seed","checkpoint","physical_lead"]).rate.nunique().eq(2).all()
    clock.to_csv(dest/"common_leads.csv.gz",index=False,compression=GZIP)
    curves = []
    for rate,p in plot_data[plot_data.checkpoint.isin((0,SNAPSHOTS[-1])) & plot_data.arm.isin(LABELS)].groupby("rate"):
        q = p.groupby(["file","arm","lead"]).mse.mean().groupby(level=["arm","lead"]).mean().unstack("arm")
        assert q.index.tolist()==list(range(1,21))
        render(q,{k:v for k,v in LABELS.items() if k in q},dest/f"numerical_rate{rate}")
        curves.append(q.reset_index().assign(rate=rate))
    pd.concat(curves,ignore_index=True).to_csv(dest/"curves.csv",index=False)
    plots = list(dest.glob("*.png"))
    assert len(plots)==4 and all(Image.open(x).size==(1500,600) for x in plots)
    write(dest/"receipt.json",dict(code=sha_file(__file__),fit=hashes,checks=gaps,new_native_denoises=0,
        new_confirmation_opened=0,products={p.name:sha_file(p) for p in dest.iterdir() if p.name!="receipt.json"}))
    cols = ["seed_set","rate","arm","reference","effect_pct","group_lo","group_hi","candidate_mse","reference_mse"]
    print(table.query("checkpoint==600 & view=='full' & metric=='mse'")[cols].round(7).to_string(index=False),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds",nargs="+",type=int,default=[42])
    main(parser.parse_args().seeds)
