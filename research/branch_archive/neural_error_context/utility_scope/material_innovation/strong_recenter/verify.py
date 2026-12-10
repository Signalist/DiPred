"""Check that the strong-anchor rerun differs only in the fixed target anchor."""

import json
import struct

import numpy as np
import pandas as pd

from fit import ARMS, HERE, REF, STRONG
from kinematics_data import digest


def main():
    out=HERE/"screen42"
    result=json.loads((out/"receipt.json").read_text())
    prior=HERE.parent/"replication/42/receipt.json"
    previous=json.loads(prior.read_text())
    assert result["identical_source_budget_receipt"]==digest(prior)
    assert result["fixed_training_mse_scale"]==previous["fixed_training_mse_scale"]
    assert result["upstream"]==previous["upstream"] and result["architecture_source"]==previous["model"]
    assert result["source"]==digest(HERE/"fit.py") and result["frozen_point"]==STRONG
    assert result["done"] and not result["controlled_transfer_data_used"] and result["confirmation_files_opened"]==0
    for arm,record in result["training"].items():
        matching=previous["training"][arm]
        assert record["anchor"]==STRONG and record["anchor"]!=matching["anchor"]
        for k in ("parameters","updates","presentations","identical_blocks_sha"):
            assert record[k]==matching[k],(arm,k)
        for step,code in record["weights"].items():
            assert code==digest(out/f"{arm}_{step}.pt")
        history=pd.read_csv(out/f"{arm}_training.csv")
        assert pd.notnull(history).all().all()
        assert history.correction_energy.iloc[0]==0 and history.step_gradient.iloc[2]>0
    raw=pd.read_csv(out/"physical_leads.csv.gz",low_memory=False)
    assert len(raw)==result["rows"]==len(ARMS+REF)*414*2*20
    keys=["domain","panel","role","stratum","file","member","origin","rate","checkpoint","arm"]
    assert raw.groupby(keys).lead.nunique().eq(20).all()
    assert np.isfinite(raw[["mse","dynamic","mean_field","lag1","lag4","energy","dot"]]).all().all()
    avg=raw.groupby(keys).mse.mean().sort_index()
    sums=raw.assign(total=raw.mean_field+raw.dynamic).groupby(keys).total.first().sort_index()
    assert np.allclose(avg,sums,atol=2e-10,rtol=4e-6)
    file=pd.read_csv(out/"files.csv.gz")
    parts=raw.groupby(keys).mse.mean().groupby(level=[k for k in keys if k not in ("member","origin")]).mean()
    stored=file.set_index(parts.index.names).sort_index()
    assert parts.index.equals(stored.index) and np.allclose(parts,stored.mse,atol=2e-10,rtol=2e-6)
    online=pd.read_csv(out/"online.csv")
    assert online.windows.sum()==12 and online.native_calls_per_window.eq(4).all()
    for image in out.glob("*.png"):
        with image.open("rb") as f:
            w,h=struct.unpack(">II",f.read(24)[16:24])
        assert w*2==h*5
    print("Verified four same-budget strong-anchor runs, 12 four-call replays", f"and {len(raw)} physical leads.")


if __name__=="__main__":
    main()
