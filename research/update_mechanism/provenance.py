"""Check local data, inherited checkpoints and previous physical-unit measurements."""
from collections import Counter
from pathlib import Path
import json
import subprocess
import zipfile
import h5py
import numpy as np
import pandas as pd
from research.reset_innovation.common import RAW, ROOT, PRIOR as CROSS, OUT as RESET, digest, write_json
from research.causal_amplitude.source import OUT as LAST
from .common import OUT,CFG

def run():
    base=pd.read_csv(LAST/"data.csv")
    assert len(base)==81 and base.sha256_first200.nunique()==81
    assert base.groupby("re").role.nunique().max()==1
    for row in base.itertuples():
        path=RAW/row.file
        assert digest(path)==row.source_file_sha256
        with h5py.File(path) as f:
            assert f["u"].shape==f["v"].shape==(row.frames,64,128)
            assert float(f["re"][()])==row.re and np.allclose(np.diff(f["t"][:].flatten()),.02,atol=4e-6,rtol=0)
    base.to_csv(OUT/"data.csv",index=False)
    scan=subprocess.run(["rg","--files","--hidden","--no-ignore","../../OLD","../../NHP-PDE",
        "../../DPOT+VAE+Di","../../TransPDE","..","-g","*.h5","-g","*.hdf5","-g","*.nc","-g","!**/.git/**","-g","!**/.cache/**"],
        cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    folders=Counter(str(Path(p).parent) for p in scan.stdout.splitlines())
    pd.DataFrame(sorted(folders.items()),columns=["directory","files"]).to_csv(OUT/"inventory.csv",index=False)
    kit=RAW.parents[2]/"realpde_t2_starting_kit_v6/example_data"
    assert "synthetic" in (kit/"make_example.py").read_text()
    cache=RAW.parents[2]/"CUI/record/structural0910/cache"
    assert all(zipfile.is_zipfile(p) for p in cache.glob("*.h5"))
    old=pd.read_csv(LAST/"matrix.csv")
    prev=old.query("back=='dipred' and phase=='warm' and arm in ['raw','base_full','old_joint','full3','direct_free','site','amp']")
    prev.to_csv(OUT/"inherited.csv",index=False)
    f=json.loads((CROSS/"sources.json").read_text())
    assert f["native_training"]["fit_frames"]==[0,200] and len(f["roles"]["fit"])==47
    write_json(OUT/"provenance.json",dict(commit=CFG["parent"],data_dir=str(RAW),verified=81,
        inaccessible_scan_entries=len(scan.stderr.splitlines()),search_status=scan.returncode,
        duplicates=json.loads((ROOT/"metadata/manifest.json").read_text())["duplicates"],
        example_generator_sha256=digest(kit/"make_example.py"),normalization=f["normalization"],
        native_training=f["native_training"]["fitting"],historical_backbone_sha256=f["hashes"],
        input_hashes={str(p.relative_to(ROOT)):digest(p) for p in [LAST/"audit.json",LAST/"validation-dipred.csv.gz",
            RESET/"lock.json",CROSS/"sources.json",ROOT/"metadata/manifest.json",*LAST.glob("source-*.pt")]}))
    print("verified real trajectory hashes, grids, dt, Re and role separation",len(base),flush=True)

if __name__=="__main__":run()
