"""Verify held/included file roles and compare their actual twenty-lead curves."""

import json

import numpy as np
import pandas as pd
from PIL import Image

from analyze_alignment import render
from crossfit_blend import MODES, OUT
from fit_anchor_factor import KEY
from kinematics_data import digest
from tangent_blend import ANCHOR, HERE


def main():
    r=json.loads((OUT/"receipt.json").read_text())
    assert r["code"]==digest(HERE/"crossfit_blend.py") and r["same_eval_anchor"]
    folds=pd.read_csv(OUT/"file_folds.csv")
    assert folds.file.nunique()==28 and folds.groupby("fold").size().eq(7).all()
    for number,trial in r["endpoints"].items():
        assert set(trial["excluded_originals"])==set(folds[folds.fold.eq(int(number))].file)
        assert trial["used_originals"]==21 and trial["used_windows"]==168
        assert len({v["batch_sha256"] for v in trial["weights"].values()})==1
        for arm,v in trial["weights"].items():
            assert digest(OUT/f"excluded_{number}"/f"{arm}.pt")==v["sha256"] and v["updates"]==720
    trained=r["fitted_heads"]
    assert set(trained)=={f"{part}:{arm}" for part in ("held_original","included_original") for arm in MODES}
    assert len({v["draws_sha256"] for v in trained.values()})==1
    for label,item in trained.items():
        stage,arm=label.split(":")
        assert item["zero_start"] and min(item["third_gradient"])>0
        for step,sha in item["weights"].items():
            assert digest(OUT/stage/f"{arm}_{step}.pt")==sha
    frame=pd.read_csv(OUT/"physical_leads.csv.gz",low_memory=False)
    key=["panel",*KEY,"lead"]
    assert len(frame)==r["score_rows"]==11760
    assert not frame.duplicated([*key,"arm"]).any()
    baseline=pd.read_csv(HERE/"records"/"true_physical_leads.csv.gz",low_memory=False)
    baseline=baseline[baseline.checkpoint.eq(720)]
    test=frame[frame.arm.eq(ANCHOR)].set_index(key).mse.sort_index()
    ref=baseline[baseline.arm.eq(ANCHOR)].set_index(key).mse.sort_index()
    assert test.index.equals(ref.index) and np.allclose(test,ref,rtol=1e-5,atol=2e-9)
    native=baseline[baseline.arm.eq("native")]
    all_=pd.concat((frame,native),ignore_index=True)
    grouping=["panel","rate","file","arm","lead"]
    curve=all_.groupby(grouping).mse.mean().groupby(
        level=[k for k in grouping if k!="file"]).mean().reset_index()
    curve.to_csv(OUT/"curves.csv",index=False)
    texts=dict(native="Native DiPred",fixed_midpoint="Frozen midpoint",
               held_original_native_recurrent="Out-of-file training center",
               included_original_native_recurrent="Included-file training center",
               held_original_history_recurrent="Out-of-file history query")
    for (panel,rate),g in curve.groupby(["panel","rate"]):
        m=g.pivot(index="lead",columns="arm",values="mse")
        assert m.index.tolist()==list(range(1,21))
        render(m,texts,OUT/f"{panel}_rate{rate}")
    imgs=list(OUT.glob("*.png"))
    assert len(imgs)==8
    for p in imgs:
        with Image.open(p) as z:
            assert z.width*2==z.height*5
    print("Verified 28 grouped training files, all new checkpoints and a common frozen midpoint across 11760 lead scores.")


if __name__=="__main__":
    main()
