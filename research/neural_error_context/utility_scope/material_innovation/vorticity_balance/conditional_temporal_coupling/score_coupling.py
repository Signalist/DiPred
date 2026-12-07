"""Score coupled increments, zero-mean controls, and source/held alignment."""

import argparse
from pathlib import Path

import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file,write
from analyze_alignment import render
from coupled_state import MODES
from fit_coupling import OUT as FIT
from fit_measured_scope import OUT as BASE,STEPS
from physical_scores import fit_scores
from score_components import checked

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"score"
REFERENCES = ("native","simple_refit","measured_mean","strong_state_history","ordinary_ridge","empirical",
              "fforma6","full_ensemble","strict_full_ensemble","source_oof_simplex","expanded_signed","expanded_motion")
NAMES = {"native":"Native DiPred","simple_refit":"SimpleRes","fixed_direct":"Frozen direct corrector",
         "graph_signed":"Coupled signed state","graph_motion":"Coupled motion control",
         "graph_mispaired":"Coupled mispaired errors","node_signed":"Local signed state",
         "stationary_signed":"Stationary temporal coupling"}


def decomposition(data):
    metrics = ["mse","dynamic_mse","twice_alignment","increment_energy","improvement","oracle_lead_sign"]
    keys = ["scope","split","arm","checkpoint","file","group"]
    out = []
    for title,keep in (("whole",data.lead.gt(0)),("first",data.lead.eq(1)),("early5",data.lead.le(5)),
                       ("late5",data.lead.ge(16))):
        subset = data[keep]
        for rate in (0,1,2):
            use = subset if rate==0 else subset[subset.rate.eq(rate)]
            originals = use.groupby(keys)[metrics].mean()
            aggregate = originals.groupby(level=keys[:4])[metrics].mean().reset_index()
            for key in metrics[2:]:
                aggregate[key+"_percent_of_fixed"] = 100*aggregate[key]/aggregate.mse
            out.append(aggregate.assign(rate=rate,segment=title))
    return pd.concat(out,ignore_index=True)


def run(seeds):
    fits = [FIT/str(s) for s in seeds]
    data = [checked(p,"physical_leads.csv.gz") for p in fits]
    parts = [checked(p,"alignment.csv.gz") for p in fits]
    old = BASE/"42"
    references = checked(old,"physical_leads.csv.gz")
    references = references[references.arm.isin(REFERENCES) & references.checkpoint.isin((0,480))].assign(checkpoint=0)
    frame = pd.concat((*data,references),ignore_index=True)
    pairs = [(a,b) for a in MODES for b in ("fixed_direct","expanded_signed","expanded_motion",
                                             "source_oof_simplex","measured_mean")]
    pairs.extend(("graph_signed",b) for b in ("graph_motion","graph_mispaired","node_signed","stationary_signed"))
    pairs.extend((("node_signed","node_motion"),("graph_motion","node_motion")))
    pairs.extend(("graph_signed",b) for b in REFERENCES[:9] if b!="measured_mean")
    dest = OUT/"_".join(map(str,seeds))
    dest.mkdir(parents=True,exist_ok=True)
    paired = fit_scores(frame,pairs,STEPS)
    paired.to_csv(dest/"paired.csv",index=False)
    decomposition(pd.concat(parts,ignore_index=True)).to_csv(dest/"alignment.csv",index=False)
    selected = frame[frame.arm.isin(NAMES) & frame.checkpoint.isin((0,480))]
    sheets = []
    for (scope,rate),group in selected.groupby(["scope","rate"]):
        t = group.groupby(["file","lead","arm"]).mse.mean().groupby(level=["lead","arm"]).mean().unstack("arm")
        assert t.index.tolist()==list(range(1,21))
        render(t,NAMES,dest/f"{scope}_{rate}")
        sheets.append(t.reset_index().assign(scope=scope,rate=rate))
    pd.concat(sheets,ignore_index=True).to_csv(dest/"curves.csv",index=False)
    images = list(dest.glob("*.png"))
    assert len(images)==8 and all(Image.open(p).size==(1500,600) for p in images)
    main = ["scope","arm","reference","metric","effect_pct","file_lo","file_hi","group_lo","group_hi"]
    summary = paired.query("view=='full' & rate==0 & checkpoint==480 & metric in ['mse','dynamic','lag1','lag4']")
    summary = summary[summary.arm.eq("graph_signed") & summary.reference.isin(("fixed_direct","graph_motion",
                            "graph_mispaired","node_signed","stationary_signed"))]
    summary[main].to_csv(dest/"primary.csv",index=False)
    write(dest/"receipt.json",dict(code=sha_file(__file__),fits={p.name:sha_file(p/"receipt.json") for p in fits},
          reference=sha_file(old/"receipt.json"),new_native_denoises=0,new_confirmation_opened=0,
          products={k.name:sha_file(k) for k in dest.iterdir() if k.name!="receipt.json"}))
    print(summary.query("metric=='mse'")[main].round(5).to_string(index=False))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",type=int,choices=(42,7,109),nargs="+",default=[42])
    run(p.parse_args().seeds)
