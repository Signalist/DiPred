"""Score the centered dynamic correction on fixed original-file validation panels."""
import argparse

import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file, write
from analyze_alignment import render
from fit_ordered import ANCHOR, DEST, REFERENCE, ROOT, STEPS
from local_frame_attention import ARMS
from run_innovations import read_json
from score_coverage import compare
from score_external import METRICS
from score_grouped import grouped_bounds
from score_signed_state import exact, signed


SCORE = ROOT/"score"
LABELS = {ANCHOR:"Frozen six-window history","native":"Native DiPred","simple_refit":"SimpleRes",
          "added_no_support":"Six-window parallel","native_ordered":"Ordered Native","native_reversed":"Reversed Native message",
          "history_ordered":"Ordered history","native_current":"Current-frame Native"}
PAIRS = [("native_ordered",r) for r in (*ARMS[1:],ANCHOR,"added_no_support","native","simple_refit",
                                         "strong_direct","ordinary_ridge","empirical")]
PAIRS.extend((a,ANCHOR) for a in ARMS[1:])


def load(file, name):
    assert sha_file(file.parent/name)==read_json(file)["products"][name]
    return pd.read_csv(file.parent/name)


def grouped(raw, label):
    result = []
    common = raw[(raw.rate.eq(1)&raw.lead.mod(2).eq(0)) | (raw.rate.eq(2)&raw.lead.le(10))]
    for view, scope, ms in (("full",raw,METRICS),("common",common,("mse",))):
        for step in STEPS:
            q = scope[scope.checkpoint.isin((0,step))]
            for panel,p in q.groupby("panel"):
                keys = ["domain","group","file","clock","label"]
                g = p.assign(clock=p.rate,label=p.arm).groupby(keys,as_index=False)[list(ms)].mean()
                for arm,ref in PAIRS:
                    for metric in ms:
                        bounds,n = grouped_bounds(g,metric,arm,ref)
                        for result_row in compare(g,metric,arm,ref):
                            rate = result_row["rate"]
                            if result_row["domain"]!="macro":
                                result.append(dict(panel=panel,seed_set=label,view=view,checkpoint=step,arm=arm,reference=ref,
                                    metric=metric,groups=n,group_lo=bounds[0,rate],group_hi=bounds[1,rate],**result_row))
    return result


def verify(raw):
    key = ["panel","file","rate","boundary","lead"]
    anchor = raw[raw.arm.eq(ANCHOR)][[*key,"mean_field","mse"]]
    check = raw[raw.arm.isin(ARMS)].merge(anchor,on=key,how="left",validate="many_to_one")
    gap = (check.mean_field_x-check.mean_field_y).abs().max()
    assert len(check)==len(anchor)*len(ARMS)*len(STEPS) and gap<1e-8
    return float(gap)


def main(seeds):
    receipt, prior = {},REFERENCE/"receipt.json"
    base = load(prior,"physical_leads.csv.gz")
    refs = base[base.checkpoint.eq(0)].copy()
    parallel = base[base.arm.isin(("added_no_support","added_zero_native")) & base.checkpoint.eq(STEPS[-1])].assign(checkpoint=0)
    refs = pd.concat((refs,parallel),ignore_index=True)
    scores, forecasts, energy, checks = [],[],[],{}
    for seed in seeds:
        p = DEST/str(seed)/"receipt.json"
        raw = load(p,"physical_leads.csv.gz")
        terms = load(p,"signed_leads.csv.gz")
        checks[str(seed)] = dict(mean_risk_maximum_gap=verify(raw),mse_decomposition_max_gap=exact(raw,terms))
        query = pd.concat((raw,refs.assign(seed=seed)),ignore_index=True)
        receipt[str(seed)] = sha_file(p)
        scores.extend(grouped(query,str(seed)))
        forecasts.append(query)
        energy.append(terms)
    all_data = pd.concat(forecasts,ignore_index=True)
    if len(seeds)>1:
        scores.extend(grouped(all_data,"all"))
    folder = SCORE/("_".join(map(str,seeds)))
    folder.mkdir(exist_ok=True,parents=True)
    table = pd.DataFrame(scores)
    table.to_csv(folder/"paired.csv",index=False)
    signed(pd.concat(energy,ignore_index=True)).to_csv(folder/"signed_summary.csv",index=False)
    vals = [*METRICS,"fluctuation","fluct_corr"]
    all_data.groupby(["panel","file","group","rate","seed","arm","checkpoint"])[vals].mean().reset_index().to_csv(
        folder/"file_scores.csv",index=False)
    charts = []
    final = all_data[all_data.checkpoint.isin((0,STEPS[-1])) & all_data.arm.isin(LABELS)]
    for (panel,rate),p in final.groupby(["panel","rate"]):
        curves = p.groupby(["file","arm","lead"]).mse.mean().groupby(level=["arm","lead"]).mean().unstack("arm")
        assert curves.index.tolist()==list(range(1,21))
        render(curves,LABELS,folder/f"{panel}_rate{rate}")
        charts.append(curves.reset_index().assign(panel=panel,rate=rate))
    pd.concat(charts,ignore_index=True).to_csv(folder/"curves.csv",index=False)
    plots = list(folder.glob("*.png"))
    assert len(plots)==8 and all(Image.open(p).size==(1500,600) for p in plots)
    write(folder/"receipt.json",dict(code=sha_file(__file__),fitted=receipt,reference=sha_file(prior),identity_checks=checks,
          new_native_denoises=0,new_confirmation_opened=0,products={p.name:sha_file(p) for p in folder.iterdir() if p.name!="receipt.json"}))
    fields = ["seed_set","panel","checkpoint","arm","reference","effect_pct","group_lo","group_hi","candidate_mse","reference_mse"]
    print(table.query("rate==0 & view=='full' & metric=='mse'")[fields].round(7).to_string(index=False),flush=True)


if __name__=="__main__":
    opt = argparse.ArgumentParser(description=__doc__)
    opt.add_argument("--seeds",type=int,nargs="+",default=[42])
    main(opt.parse_args().seeds)
