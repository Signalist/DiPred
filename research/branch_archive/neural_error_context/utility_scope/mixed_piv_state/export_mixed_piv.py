"""Copy the previously opened and already issued measured banks into a local bridge."""

import json
import os
from pathlib import Path

import torch

from acquire_poitiers import sha_file, write
from dataset_v5 import LOCAL
from fit_measured_scope import load

HERE = Path(__file__).resolve().parent
CACHE = LOCAL / "mixed_piv_state"
OUT = HERE / "measured_export"


def main():
    OUT.mkdir(exist_ok=True)
    path = CACHE / "approved_measured_input.pt"
    receipt = OUT / "receipt.json"
    if path.exists() and receipt.exists():
        assert sha_file(path) == json.loads(receipt.read_text())["cache_sha256"]
        return
    groups, _, _, _, identity = load()
    bundle = {}
    for name, pack in groups.items():
        keep = ("native", "simple_refit", "strong_direct", "ordinary_ridge", "empirical",
                "strong_state_history", "measured_mean", "full_ensemble", "fforma6")
        refs = {k: pack["refs"][k].contiguous().to(torch.float32) for k in keep if k in pack["refs"]}
        targets = pack["y"].contiguous().to(torch.float32)
        x = pack["x"].contiguous().to(torch.float32)
        assert x.shape == targets.shape and x.shape[1:] == (2,20,32,64)
        assert all(v.shape == x.shape and v.isfinite().all() for v in (*refs.values(), x, targets))
        m = pack["rows"].copy()
        m["group"] = m.group.astype(int)
        assert not m.duplicated(["file","boundary","rate"]).any()
        assert (m.dt-m.rate*.02).abs().max()<2e-5
        bundle[name] = dict(x=x,y=targets,refs=refs,rows=m.to_dict("records"))
        m[["domain","group","file","boundary","rate","dt"]].to_csv(OUT/f"{name}.csv",index=False)
    CACHE.mkdir(parents=True,exist_ok=True)
    candidate = path.with_suffix(f".{os.getpid()}.part")
    torch.save(bundle,candidate)
    candidate.replace(path)
    write(receipt,dict(cache=path.name,cache_sha256=sha_file(path),sources=identity,
                       counts={k:len(v["x"]) for k,v in bundle.items()},code=sha_file(Path(__file__)),
                       existing_issued_only=True,new_native_denoises=0,new_confirmation_opened=0,
                       products={p.name:sha_file(p) for p in OUT.glob("*.csv")}))
    print("Verified measured caches", {k:len(v["x"]) for k,v in bundle.items()},flush=True)


if __name__=="__main__":
    main()
