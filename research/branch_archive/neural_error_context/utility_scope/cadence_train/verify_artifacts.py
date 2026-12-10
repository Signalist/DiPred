"""Independently check raw point metrics, physical correction utility and weight hashes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

HERE=Path(__file__).resolve().parent
KEYS=["role","domain","file","rate","member","origin","seed","arm"]

def verify(folder):
    scored=pd.read_csv(folder/"physical_leads.csv.gz",low_memory=False)
    assert not scored.duplicated(KEYS+["lead"]).any()
    assert set(scored.lead)==set(range(1,21))
    joined=scored.groupby(KEYS)[["mse","dynamic","mean_field","dot","energy"]].mean()
    assert (scored.groupby(KEYS).size()==20).all()
    h=joined.xs("fixed_H",level="arm").mse.rename("fixed_history")
    joined=joined.join(h)
    split=joined.mse-joined.dynamic-joined.mean_field
    utility=joined.fixed_history-joined.mse-2*joined["dot"]+joined.energy
    assert np.allclose(joined.mse,joined.dynamic+joined.mean_field,atol=1.e-12,rtol=3.e-6)
    assert (utility.abs() <= 3.e-6*joined[["fixed_history","mse"]].max(axis=1)).all()
    receipt=json.loads((folder/"receipt.json").read_text())
    assert all(hashlib.sha256((HERE/n).read_bytes()).hexdigest()==s for n,s in receipt["weights"].items())
    f=sorted((folder/"figures").glob("*.png"))
    assert len(f)==23 and all(Image.open(p).size==(1500,600) for p in f)
    result=dict(rows=len(scored),windows_by_arm_and_seed=len(joined),exact_weight_receipts=len(receipt["weights"]),
                variance_decomposition_max_abs=float(split.abs().max()),utility_identity_max_abs=float(utility.abs().max()),
                validation_groups=len(scored[["role","domain","rate"]].drop_duplicates()),curves=len(f),
                actual_forecast_leads=20)
    (folder/"artifact_verification.json").write_text(json.dumps(result,indent=2)+"\n")
    print(folder.name,result,flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders",type=Path,nargs="*",default=[HERE])
    arg=parser.parse_args()
    for folder in arg.folders:
        verify(folder.resolve())
