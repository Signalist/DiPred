"""Check the fixed seeds and draw the verified average of their physical lead losses."""

import json

import numpy as np
import pandas as pd
from PIL import Image

from analogue import ID
from analyze_alignment import paired, render
from fit_material import REFERENCES
from kinematics_data import digest
from replicate import OUT, SEEDS
from residual_neural import ARMS, HERE, STRONG


def main():
    stamp=json.loads((OUT/"receipt.json").read_text())
    assert stamp["code"]==digest(HERE/"replicate.py")
    assert stamp["seeds"]==list(SEEDS) and stamp["confirmation_opened"]==stamp["native_calls"]==0
    data=[]
    for seed in SEEDS:
        if seed==42:
            f=HERE/"lead_balance"/"balanced"/"physical_leads.csv.gz"
            assert digest(f)==stamp["baseline_seed42"]
        else:
            p=OUT/str(seed)
            f=p/"physical_leads.csv.gz"
            trace=json.loads((p/"receipt.json").read_text())
            start=trace["weights"]
            for k in ("batches_sha256","params","presentations"):
                assert len({arm["first"][k] for arm in start.values()})==1
            assert len({arm["continued"]["same_updates_sha256"] for arm in start.values()})==1
            for arm,v in start.items():
                assert v["first"]["exact_zero_start"] and v["first"]["step3_state_grad"]>0
                assert digest(p/"start"/f"{arm}_360.pt")==v["first"]["weights"]["360"]==v["continued"]["initial"]
                assert digest(p/f"{arm}_720.pt")==v["continued"]["weight"]
        leads=pd.read_csv(f,low_memory=False)
        assert set(leads.arm)==set(ARMS+REFERENCES)
        assert len(leads)==49400 and not leads.duplicated([*ID,"lead","arm"]).any()
        assert leads.groupby([*ID,"arm"],dropna=False).lead.size().eq(20).all()
        data.append(leads.assign(seed=seed))
    raw=pd.concat(data,ignore_index=True)
    assert len(raw)==stamp["score_rows"]
    controlled=raw[raw.domain.eq("numerical_controlled_cylinder")].copy()
    assert controlled.file.nunique()==stamp["held_original_controls"]
    keys=["role","domain","file","rate","boundary","member","origin","arm","lead"]
    a=controlled.groupby(keys).mse.mean().unstack("arm")
    old=pd.read_csv(HERE.parents[1]/"material_innovation"/"replication"/"rates_physical_leads.csv.gz",low_memory=False)
    old=old[old.domain.eq("numerical_controlled_cylinder")&old.experiment.eq("replication")&old.window.eq("all_20")]
    hist=old.groupby(keys).mse.mean().unstack("arm")
    assert a.index.equals(hist.index)
    for constant in (STRONG,"simple_refit","native"):
        assert np.allclose(a[constant],hist[constant],rtol=1e-5,atol=2e-9)
    a=a.assign(previous_moving=hist["native_material"]).reset_index()
    clock=(a.rate.eq(1)&a.lead.mod(2).eq(0))|(a.rate.eq(2)&a.lead.le(10))
    scopes={"full20":a,"first":a[a.lead.eq(1)],"common_time":a[clock]}
    scores=[]
    for name,rows in scopes.items():
        for rate,g in rows.groupby("rate"):
            melted=g.melt(id_vars=["role","domain","file","rate"],value_vars=["native_recurrent","previous_moving"],
                          var_name="arm",value_name="mse")
            s=paired(melted,"mse","arm","native_recurrent","previous_moving")
            scores.append(dict(scope=name,rate=rate,**s))
    pd.DataFrame(scores).to_csv(OUT/"previous_moving_paired.csv",index=False)
    curves=a.groupby(["file","rate","lead"]).mean(numeric_only=True).groupby(level=["rate","lead"]).mean()
    curves.to_csv(OUT/"controlled_curves.csv")
    labels=dict(native="Native DiPred",simple_refit="Frozen SimpleRes",prior_final="Frozen strong point",
                native_recurrent="Native recurrent",native_parallel="Matched parallel",
                history_recurrent="History recurrent",displaced_recurrent="Displaced Native",
                previous_moving="Previous moving model")
    for rate,z in curves.groupby(level="rate"):
        render(z.droplevel("rate"),labels,OUT/f"controlled_rate{rate}_seed_mean")
    for name in OUT.glob("*.png"):
        with Image.open(name) as image:
            assert image.width*2==image.height*5
    print("Verified",len(raw),"lead rows across fixed seeds; matched",len(a),
          "identical physical leads against the previous moving model.")


if __name__=="__main__":
    main()
