"""Verify fold separation, exact oracle results, and observed-only issuance."""

import json
import struct

import numpy as np
import pandas as pd
import torch

from kinematics_data import digest

from extract import BASELINES, HERE, MODELS
from features import CHUNKS, MODES
from risk_model import FOLDS, SEEDS, blocks, risk, simplex_optimal
from screen import OUT, read


def main():
    receipt=json.loads((OUT/"receipt.json").read_text())
    assert receipt["seed"]==list(SEEDS) and receipt["fits"]==75
    assert receipt["model"]==digest(OUT/"fit_weights.pt") and receipt["code"]==digest(HERE/"screen.py")
    assert receipt["risk_model"]==digest(HERE/"risk_model.py")
    a,b,original=read()
    assert receipt["original"]==original and receipt["confirmation_files_opened"]==0
    folds=pd.read_csv(OUT/"file_folds.csv")
    assert len(folds)==63 and folds.groupby(["domain","file"]).fold.nunique().eq(1).all()
    raw=pd.read_csv(OUT/"physical_leads.csv.gz",low_memory=False)
    assert len(raw)==sum(receipt["data_rows"].values())==261000
    groups=["cohort","panel","file","domain","rate","member","origin","arm","seed"]
    assert raw.groupby(groups).lead.nunique().eq(20).all()
    metrics=["mse","dynamic","mean_field","lag1","lag4","energy","dot"]
    assert np.isfinite(raw[metrics]).all().all()
    q=raw.groupby(groups).mse.mean()
    e=raw.assign(check=raw.dynamic+raw.mean_field).groupby(groups).check.first()
    assert np.allclose(q,e,rtol=1e-5,atol=1e-9)
    weights=pd.read_csv(OUT/"choices.csv.gz",low_memory=False)
    domain_files=weights[weights.cohort.eq("development")].merge(folds,on=["domain","file"])
    assert (domain_files.fold_x==domain_files.fold_y).all()
    assert weights[weights.cohort.eq("extension")].fold.eq(-1).all()
    assert len(weights[weights.arm.eq("signed")])==450*len(SEEDS)*len(CHUNKS)
    assert (weights.h_weight+weights.m_weight<1.000001).all()
    assert weights[weights.arm.eq("only_history")].m_weight.eq(0).all()
    model=torch.load(OUT/"fit_weights.pt",map_location="cpu",weights_only=False)
    for k,w in model.items():
        assert set(w["feedback"])=={f"{m}/{s}" for m in MODES for s in SEEDS}
        assert len({v["parameters"] for v in w["feedback"].values()})==1
        expected=414 if k=="all" else len(a["table"].merge(folds[folds.fold.ne(int(k))],on=["domain","file"]))
        assert expected==w["fit_windows"]
    for p in (a,b):
        v=blocks(p["stats"])
        r=risk(v,simplex_optimal(v))
        for _,j in enumerate(([0.,0.],[1.,0.],[0.,1.])):
            assert (r<=risk(v,torch.tensor(j))+1e-11).all()
    audit=pd.read_csv(OUT/"online.csv")
    assert len(audit)==6 and audit.native_calls_each.eq(4).all() and audit.history_input_nan_invariance.all()
    proof=json.loads((HERE/"direction_limit/receipt.json").read_text())
    assert proof["physical_leads"]==90000 and proof["identical_energy_bound"] and proof["target_visible_diagnostic"]
    for figures in OUT.glob("*.png"):
        with figures.open("rb") as f:
            width,height=struct.unpack(">II",f.read(24)[16:24])
        assert width*2==height*5
    print("Verified 75 fitted models, file-grouped folds, 261000 physical leads, 90000 geometric oracle scores, "
          "and the six observed-only four-step replays.")


if __name__=="__main__":
    main()
