"""Score the learned odd increment and the matched direction controls."""

import argparse
from pathlib import Path

import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file, write
from analyze_alignment import render
from fit_direction import OUT as FIT
from fit_measured_scope import OUT as PREV, STEPS, SEEDS
from physical_scores import fit_scores
from score_components import checked
from score_strict_support import alignment
from support_direction import ARMS

ROOT = Path(__file__).resolve().parent
REFS = ("measured_mean","native","simple_refit","ordinary_ridge","source_oof_simplex")
NAMES = {"fixed_direct":"Fixed direct corrector","unique_signed":"Motion-orthogonal signed",
         "native":"Native DiPred","simple_refit":"SimpleRes",
         "unique_mispaired":"Mispaired error","unique_motion":"Matched motion","raw_signed":"Raw signed error"}


def run(seeds):
    recorded,terms,bindings = [],[],{}
    for seed in seeds:
        result = FIT/str(seed)
        recorded.append(checked(result,"physical_leads.csv.gz"))
        terms.append(checked(result,"components.csv.gz"))
        bindings[str(seed)] = sha_file(result/"receipt.json")
    # The deployed direct point was frozen at seed 42 for every branch.
    source = PREV/"42"
    frozen = checked(source,"physical_leads.csv.gz")
    primary = frozen[frozen.checkpoint.eq(0)&frozen.arm.isin(REFS)]
    others = frozen[frozen.checkpoint.eq(480)&frozen.arm.isin(("expanded_signed","expanded_motion"))].assign(checkpoint=0)
    rows = pd.concat((*recorded,primary,others),ignore_index=True)
    out = ROOT/"odd_score"/"_".join(map(str,seeds))
    out.mkdir(parents=True,exist_ok=True)
    pairs = [("unique_signed",ref) for ref in (*ARMS[1:],*REFS,"expanded_signed","expanded_motion")]
    pairs.extend((arm,"fixed_direct") for arm in ARMS)
    table = fit_scores(rows,pairs,STEPS)
    table.to_csv(out/"paired.csv",index=False)
    values = pd.concat(terms,ignore_index=True)
    alignment(values).to_csv(out/"alignment.csv",index=False)
    key = ["scope","split","arm","checkpoint","file","group","rate"]
    metrics = ["base_mse","twice_alignment","increment_energy","improvement","oracle_lead_sign_gain","lead_sign"]
    frame = values.groupby(key,as_index=False)[metrics].mean()
    frame["lead_sign_agreement"] = (frame.lead_sign+1)*0.5
    frame.to_csv(out/"alignment_files.csv",index=False)
    r = rows[rows.arm.isin(NAMES)&rows.checkpoint.isin((0,STEPS[-1]))]
    curves = []
    for (scope,rate),group in r.groupby(["scope","rate"]):
        p = group.groupby(["file","arm","lead"]).mse.mean().groupby(level=["arm","lead"]).mean().unstack("arm")
        assert p.index.tolist()==list(range(1,21))
        render(p,NAMES,out/f"{scope}_{rate}")
        curves.append(p.reset_index().assign(scope=scope,rate=rate))
    pd.concat(curves,ignore_index=True).to_csv(out/"curves.csv",index=False)
    images = list(out.glob("*.png"))
    assert len(images)==8 and all(Image.open(p).size==(1500,600) for p in images)
    write(out/"receipt.json",dict(code=sha_file(__file__),fits=bindings,prior=sha_file(source/"receipt.json"),
          new_native_denoises=0,new_confirmation_opened=0,
          products={p.name:sha_file(p) for p in out.iterdir() if p.name!="receipt.json"}))
    print(table.query("view=='full'&rate==0&checkpoint==480&metric=='mse'")[
        ["scope","arm","reference","effect_pct","file_lo","file_hi","group_lo","group_hi"]].round(5).to_string(index=False))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",nargs="+",type=int,choices=SEEDS,default=[42])
    run(p.parse_args().seeds)
