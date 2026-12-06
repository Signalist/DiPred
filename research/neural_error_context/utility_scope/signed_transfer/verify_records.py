"""Verify all committed model identities, complete physical curves, and grouped probe folds."""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

HERE=Path(__file__).resolve().parent
KEY=["role","domain","file","member","origin","rate","arm","seed"]
G=["role","domain","rate","arm","seed"]

def sha(s):
    return hashlib.sha256(s).hexdigest()

def path_hash(p):
    return sha(p.read_bytes())

def known_code():
    paths=list(HERE.glob("*.py"))+list((HERE/"source_snapshots").iterdir())
    return {sha(gzip.decompress(p.read_bytes()) if p.suffix==".gz" else p.read_bytes()) for p in paths}

def run():
    results={}
    known=known_code()
    for name in ("neural","neural_free","reflection"):
        root=HERE/name
        d=pd.read_csv(root/"physical_leads.csv.gz",low_memory=False)
        assert not d.duplicated(KEY+["lead"]).any() and (d.groupby(KEY).lead.nunique()==20).all()
        m=d.groupby(KEY)[["mse","dynamic","mean_field"]].mean()
        assert np.allclose(m.mse,m.dynamic+m.mean_field,atol=1e-11,rtol=3.e-6)
        curves=pd.read_csv(root/"curves.csv")
        assert set(curves.lead)==set(range(1,21)) and (curves.groupby(G).lead.nunique()==20).all()
        figs=list((root/"figures").glob("*.png"))
        assert len(figs)==22 and all(Image.open(p).size==(1500,600) for p in figs)
        refs=json.loads((root/"score_receipt.json").read_text())["weights"]
        for p,digest in refs.items():
            assert path_hash(root/p)==digest
            info=json.loads((root/(Path(p).stem+"_identity.json")).read_text())
            assert info["checkpoint_sha"]==digest and {info["code"],info["model_code"]}.issubset(known)
        audit=pd.read_csv(root/"issue_audit.csv")
        assert (audit.batch_delta<1e-5).all() and (audit.relative_mse_delta<.005).all()
        assert (audit.denoises==np.where(audit.arm.str.startswith("history"),0,4)).all()
        results[name]=dict(rows=len(d),curves=len(figs),model_hashes=len(refs),audit_arms=len(audit))
    cols=["role","domain","file","rate","lead","direction","mode","fold","member","origin"]
    probe=pd.read_csv(HERE/"probe_final/probe_raw.csv.gz",usecols=cols)
    assert not probe.duplicated([k for k in cols if k!="fold"]).any()
    initial=probe[probe.role.eq("sim_fit")]
    assert (initial.groupby(["domain","file"]).fold.nunique()==1).all()
    assert set(initial.fold)=={0,1,2,3}
    pairs=pd.read_csv(HERE/"probe_final/same_time_orientation.csv")
    assert (pairs.groupby("direction").size()==120).all()
    results["probe"]=dict(point_leads=len(probe),fit_folds=4,paired_endpoints=120)
    (HERE/"delivery_audit.json").write_text(json.dumps(results,indent=2)+"\n")
    print(results)

if __name__=="__main__":
    run()
