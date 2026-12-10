"""Report alignment, sensitivity, held-out physical risk and late-time behavior."""

import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file
from analyze_alignment import render
from detail_state import MODES
from fit_detail import OUT
from fit_horizon_state import save_receipt
from fit_measured_scope import STEPS
from fit_private import OUT as PRIVATE
from physical_scores import fit_scores
from score_components import checked
from score_horizon import interval_raw
from score_private import KEYS, common_times, compare_prior

NAMES = {"native":"Native DiPred","simple_refit":"SimpleRes","fixed_motion":"Frozen direct",
         "parallel_seed":"Parallel coarse state","joint_by_rate_lead":"Joint source fit",
         "detail_aligned":"Aligned blocks","detail_misplaced":"Wrong-position blocks","detail_motion":"Motion detail"}


def run():
    path = OUT / "42"
    raw = checked(path,"physical_leads.csv.gz")
    private = checked(PRIVATE / "main/42","physical_leads.csv.gz").query(
        "arm in ['fixed_motion','seed_only','parallel_seed']",
    )
    refs = compare_prior()
    q = pd.concat((raw,private,refs),ignore_index=True)
    main = MODES[0]
    pairs = [(main,a) for a in (*MODES[1:],"detail_erased","native","simple_refit","parallel_seed",
                                "fixed_motion","seed_only","joint_by_rate_lead","ordinary_ridge","frozen_signed_parallel")]
    out = OUT / "score"
    out.mkdir(exist_ok=True)
    paired = fit_scores(q,pairs,STEPS)
    paired.to_csv(out/"paired.csv",index=False)
    interval_raw(q,pairs).to_csv(out/"interval_paired.csv",index=False)
    common_times(q,pairs).to_csv(out/"common_time_paired.csv",index=False)
    file = checked(path,"detail_sensitivity.csv")
    reference = raw.query("arm=='detail_erased' and checkpoint==480")
    full = raw.query("arm==@main and checkpoint==480")
    effect = full.merge(reference,on=KEYS,validate="one_to_one").merge(file,on=KEYS,validate="one_to_one")
    assert len(effect)==len(file)==len(full)
    e = effect.spatial_change_rms**2
    compact = effect[KEYS].assign(mse_without=effect.mse_y,spatial_energy=e,
                                  utility=effect.mse_y-effect.mse_x,
                                  twice_alignment=effect.mse_y-effect.mse_x+e)
    compact.to_csv(out/"state_utility.csv",index=False)
    curves=[]
    for (scope,rate), table in q[q.arm.isin(NAMES)&q.checkpoint.isin((0,480))].groupby(["scope","rate"]):
        per_file = table.groupby(["file","arm","lead"]).mse.mean()
        points = per_file.groupby(level=["arm","lead"]).mean().unstack("arm")
        assert points.index.tolist()==list(range(1,21))
        render(points,NAMES,out/f"{scope}_{rate}")
        curves.append(points.reset_index().assign(scope=scope,rate=rate))
    pd.concat(curves,ignore_index=True).to_csv(out/"curves.csv",index=False)
    assert len(list(out.glob("*.png")))==8 and all(Image.open(f).size==(1500,600) for f in out.glob("*.png"))
    save_receipt(out,"receipt.json",code=sha_file(__file__),fits=sha_file(path/"receipt.json"),
                 new_native_denoises=0,new_confirmation_opened=0)
    col=["scope","metric","arm","reference","effect_pct","file_lo","file_hi","group_lo","group_hi"]
    print(paired.query("view=='full' and rate==0 and checkpoint==480 and metric in ['mse','dynamic']")[col]
          .round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
