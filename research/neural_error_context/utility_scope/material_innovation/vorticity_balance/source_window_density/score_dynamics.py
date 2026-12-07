"""Score the actual recurrent state against its same-window parallel comparators."""
import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file, write
from analyze_alignment import render
from fit_dynamics import FIT, OUT, ROOT, STEPS
from fit_signed_state import BASE, PURE
from run_innovations import read_json
from score_coverage import compare
from score_external import METRICS
from score_grouped import grouped_bounds
from score_signed_state import exact, signed


SCORE = ROOT/"dynamics_score"
PAIRS = (
    ("one_no_support","added_no_support"),
    ("four_no_support","added_no_support"),
    ("four_no_support","one_no_support"),
    ("four_no_support",BASE),
    ("one_no_support",BASE),
    ("four_signed","added_fixed"),
    ("four_signed","four_no_support"),
    ("four_signed","four_zero_native"),
    ("four_zero_native","added_zero_native"),
    ("four_signed",BASE),
    ("four_zero_native",PURE),
    ("four_signed","simple_refit"),
    ("four_signed","native"),
    ("four_signed","strong_direct"),
    ("four_signed","ordinary_ridge"),
    ("four_signed","empirical"),
)
LABELS = dict(native="Native DiPred", simple_refit="SimpleRes", added_no_support="Matched parallel",
              one_no_support="One state", four_no_support="Four states", four_signed="Four states + hindcast",
              four_zero_native="Four states, zero Native")
LABELS[BASE] = "Frozen measured mean"


def records(p):
    r = read_json(p/"receipt.json")
    for name,h in r["products"].items():
        assert sha_file(p/name)==h
    return pd.read_csv(p/"physical_leads.csv.gz"), pd.read_csv(p/"signed_leads.csv.gz")


def paired(raw):
    rows = []
    for step in STEPS:
        f = raw[raw.checkpoint.isin((0,step))]
        shared = f[(f.rate.eq(1)&f.lead.mod(2).eq(0)) | (f.rate.eq(2)&f.lead.le(10))]
        for view,data,metrics in (("full",f,METRICS),("common",shared,("mse",))):
            for panel,p in data.groupby("panel"):
                names = ["domain","file","group","clock","label"]
                files = p.assign(clock=p.rate,label=p.arm).groupby(names,as_index=False)[list(metrics)].mean()
                for arm,ref in PAIRS:
                    for metric in metrics:
                        bounds,count = grouped_bounds(files,metric,arm,ref)
                        for v in compare(files,metric,arm,ref):
                            if v["domain"]!="macro":
                                rate = v["rate"]
                                rows.append(dict(panel=panel,checkpoint=step,view=view,metric=metric,arm=arm,reference=ref,
                                                 groups=count,group_lo=bounds[0,rate],group_hi=bounds[1,rate],**v))
    return pd.DataFrame(rows)


def main():
    prefix, fit = OUT/"42", FIT/"42"
    assert read_json(prefix/"receipt.json")["parallel"]==sha_file(fit/"receipt.json")
    tests, terms = records(prefix)
    controls, _ = records(fit)
    gap = exact(tests,terms)
    raw = pd.concat((tests,controls),ignore_index=True)
    SCORE.mkdir(exist_ok=True)
    table = paired(raw)
    table.to_csv(SCORE/"paired.csv",index=False)
    signed(terms).to_csv(SCORE/"signed_summary.csv",index=False)
    graphs = []
    for (panel,rate), p in raw[raw.checkpoint.isin((0,STEPS[-1]))].groupby(["panel","rate"]):
        cell = p[p.arm.isin(LABELS)].groupby(["file","arm","lead"]).mse.mean().groupby(level=["arm","lead"]).mean().unstack("arm")
        assert cell.index.tolist()==list(range(1,21))
        render(cell,LABELS,SCORE/f"{panel}_rate{rate}")
        graphs.append(cell.reset_index().assign(panel=panel,rate=rate))
    pd.concat(graphs,ignore_index=True).to_csv(SCORE/"curves.csv",index=False)
    figs = list(SCORE.glob("*.png"))
    assert len(figs)==8 and all(Image.open(q).size==(1500,600) for q in figs)
    write(SCORE/"receipt.json",dict(code=sha_file(__file__),fit=sha_file(prefix/"receipt.json"),
        parallel=sha_file(fit/"receipt.json"),max_physical_mse_gap=gap,new_native_denoises=0,new_confirmation_opened=0,
        products={p.name:sha_file(p) for p in SCORE.iterdir() if p.name!="receipt.json"}))
    fields = ["panel","checkpoint","arm","reference","effect_pct","group_lo","group_hi","candidate_mse","reference_mse"]
    print(table.query("view=='full' & rate==0 & metric=='mse'")[fields].round(7).to_string(index=False),flush=True)


if __name__=="__main__":
    main()
