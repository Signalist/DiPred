"""Reuse the prior complete inventory. Inspect the known measured directory for actual changes."""
import json
import pandas as pd
import h5py
import numpy as np
from .common import OUT,CFG,write_json,digest
from research.reset_innovation.common import RAW
from research.solver_features.core import OUT as SOURCE
from research.update_mechanism.common import OUT as U
def run():
    manifest=pd.read_csv(SOURCE/"data.csv")
    provenance=json.loads((SOURCE/"provenance.json").read_text())
    extra={p.name for p in RAW.glob("*.h5")}-set(manifest.file)
    assert extra=={x["excluded"] for x in provenance["duplicates"]}
    checked=0
    for row in manifest.itertuples():
        p=RAW/row.file
        assert p.is_file()
        if p.stat().st_mtime>(SOURCE/"provenance.json").stat().st_mtime:
            assert digest(p)==row.source_file_sha256
            checked+=1
        with h5py.File(p) as f:
            assert f["u"].shape==f["v"].shape==(row.frames,64,128) and float(f["re"][()])==row.re
            assert np.allclose(np.diff(f["t"][:].flatten()),.02,atol=4e-6,rtol=0)
    assert manifest.groupby("re").role.nunique().max()==1
    manifest.to_csv(OUT/"data.csv",index=False)
    write_json(OUT/"provenance.json",dict(parent=CFG["parent"],manifest=digest(SOURCE/"data.csv"),
        old_audit=digest(SOURCE/"audit.json"),previous_inventory=digest(SOURCE/"inventory.csv"),
        duplicates=provenance["duplicates"],native_training=provenance["native_training"],
        backbone_sha=provenance["historical_backbone_sha256"],changed_files_rehashed=checked,
        full3_selection=digest(U/"lock-dipred.json"),measured_dir=str(RAW)))
    print("known measured directory verified",len(manifest),"unique files; extra",extra)
if __name__=="__main__":run()
