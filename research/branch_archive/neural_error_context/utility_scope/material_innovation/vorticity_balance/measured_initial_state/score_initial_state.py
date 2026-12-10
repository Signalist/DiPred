"""Produce unified complete-horizon physical comparisons and figures."""

from pathlib import Path

import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file,write
from analyze_alignment import render
from fit_initial_seed import OUT as SEED_MODELS
from fit_measured_scope import OUT as BASE,SEEDS
from initial_inputs import ROOT
from physical_scores import fit_scores
from score_components import checked

OUT=ROOT/"score"
NAMES={"native":"Native DiPred","simple_refit":"SimpleRes","fixed_motion":"Frozen direct motion",
       "seed_signed":"Learned first correction","seed_motion":"Matched motion seed",
       "frame_coefficients":"Source fit by lead","frame_coefficients_zero_mean":"Source fit, zero mean",
       "bridge_aligned":"Learned boundary state","transport_seed":"Learned seed transport","parallel_seed":"Parallel seed readout"}


def selected(p,modes,checkpoint=None):
    s=checked(p,"physical_leads.csv.gz")
    if checkpoint is not None:
        s=s[s.checkpoint.eq(checkpoint)]
    return s[s.arm.isin(modes)]


def run():
    phases={
        "probe":ROOT/"probe","coefficient":ROOT/"frame_reference","seed42":SEED_MODELS/"42",
        "seed7":SEED_MODELS/"7","seed109":SEED_MODELS/"109","native":BASE/"42",
        "bridge":ROOT/"bridge"/"42","transport":ROOT/"transport","strict":ROOT/"strict_comparison"
    }
    q=[selected(phases["probe"],("fixed_motion","source_axes","ridge_motion")),
       selected(phases["coefficient"],("frame_coefficients","frame_coefficients_no_explicit_native","frame_coefficients_zero_mean")),
       selected(phases["native"],("native","simple_refit","measured_mean","source_oof_simplex","ordinary_ridge"),0),
       selected(phases["bridge"],("bridge_aligned","bridge_motion","bridge_parallel","bridge_motion_support"),480),
       selected(phases["transport"],("transport_seed","parallel_seed","transport_motion","transport_blank"),480),
       selected(phases["strict"],("strict_motion","strict_seed_signed"))]
    for seed in SEEDS:
        q.append(selected(phases[f"seed{seed}"],("seed_signed","seed_motion","seed_mispaired","seed_blank",
                                               "seed_history_query","seed_axes"),480))
    raw=pd.concat(q,ignore_index=True)
    keys=["scope","file","boundary","rate","seed","arm","checkpoint"]
    assert not raw.duplicated(keys+["lead"]).any() and raw.groupby(keys).lead.nunique().eq(20).all()
    modes=("seed_signed","seed_motion","bridge_aligned","transport_seed","frame_coefficients")
    refs=("native","simple_refit","fixed_motion","frame_coefficients_zero_mean","ordinary_ridge","source_oof_simplex")
    pairs=[(a,b) for a in modes for b in refs]
    pairs += [("seed_signed",r) for r in ("seed_blank","seed_motion","seed_mispaired",
                                         "seed_history_query","seed_axes","source_axes","frame_coefficients",
                                         "strict_seed_signed")]
    pairs += [(a,b) for a in ("transport_seed","bridge_aligned") for b in ("seed_signed","frame_coefficients")]
    score=fit_scores(raw,pairs,(480,))
    OUT.mkdir(exist_ok=True)
    score.to_csv(OUT/"paired.csv",index=False)
    curves=[]
    chosen=raw[raw.arm.isin(NAMES)]
    for (scope,rate),group in chosen.groupby(["scope","rate"]):
        frame=group.groupby(["file","arm","lead"]).mse.mean().groupby(level=["arm","lead"]).mean().unstack("arm")
        assert frame.index.tolist()==list(range(1,21))
        render(frame,NAMES,OUT/f"{scope}_{rate}")
        curves.append(frame.reset_index().assign(scope=scope,rate=rate))
    pd.concat(curves,ignore_index=True).to_csv(OUT/"curves.csv",index=False)
    images=list(OUT.glob("*.png"))
    assert len(images)==8 and all(Image.open(f).size==(1500,600) for f in images)
    files=("paired.csv","curves.csv")
    write(OUT/"receipt.json",dict(code=sha_file(__file__),inputs={k:sha_file(p/"receipt.json") for k,p in phases.items()},
          new_native_denoises=0,new_confirmation_opened=0,
          products={p.name:sha_file(p) for p in (*images,*(OUT/f for f in files))}))
    print(score.query("arm=='seed_signed' & view=='full' & rate==0 & metric in ['mse','first']")[
        ["scope","metric","reference","effect_pct","file_lo","file_hi","group_lo","group_hi"]].round(5).to_string(index=False))


if __name__=="__main__":
    run()
