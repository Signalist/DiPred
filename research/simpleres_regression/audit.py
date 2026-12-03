"""Verify source, normalization, matched training parity and cohort identity."""
import json
from collections import Counter
import hashlib
import h5py
import numpy as np
import torch
from research.diffusion_ts.data import load_simple
from research.residual_20to20.data import digest, roles
from research.structured_residual.core import Native
from .data import OUT,ROOT,RAW,CACHE,TS,CFG,save,base_data


def main():
    n=Native()
    audit=dict(backbone=n.provenance(),roles={},weight_parity={})
    records=roles()
    m=json.loads((ROOT/"metadata/manifest.json").read_text())["files"]
    records["confirmation"]=m["calibration"]+m["test"]
    seen=set()
    for role,cohort in records.items():
        assert not seen.intersection(r["sha256_first200"] for r in cohort)
        times=[]
        for r in cohort:
            with h5py.File(RAW/r["file"]) as f:
                first=np.stack([f[k][:200,::2,::2] for k in ("u","v")]).astype(np.float32)
                assert hashlib.sha256(first.tobytes()).hexdigest()==r["sha256_first200"]
                t=f["t"][:].ravel()
                times.extend(np.diff(t).tolist())
                assert np.isclose(float(np.asarray(f["re"])),r["re"])
            assert r["sha256_first200"] not in seen
            seen.add(r["sha256_first200"])
        audit["roles"][role]=dict(files=len(cohort),group_counts=dict(Counter(r["group"] for r in cohort)),
                                  dt_min=min(times),dt_max=max(times),dt_median=float(np.median(times)))
    for seed in CFG["seeds"]:
        model,mu,sd,checksum=load_simple(seed,"cpu")
        other=torch.load(CACHE/f"flat.norm.sparse-{seed}-last.pt",map_location="cpu")
        diff=max((v-other["model"][k]).abs().max().item() for k,v in model.state_dict().items())
        assert diff==0
        audit["weight_parity"][str(seed)]=dict(max_abs_diff=diff,original_sha256=checksum)
    audit["normalization"]=dict(mu=mu.flatten().tolist(),sd=sd.flatten().tolist(),v_over_u=float((sd.flatten()[0]/sd.flatten()[1])**2))
    audit["archived_sources"]={p.name:digest(p) for p in sorted((OUT.parent/"references").glob("*"))}
    save(OUT/"audit.json",audit)
    print("Verified",len(seen),"distinct measured prefixes and all three re-trained 900-step C0 parameter sets.")


if __name__=="__main__":
    main()
