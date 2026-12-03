"""End-to-end parity for the H-only prediction entry and historical cross-Re scores."""
import json
import numpy as np
import pandas as pd
import torch
from .data import OUT, CFG, confirm, save
from .predict import forecast


def main():
    h,b,y,meta=confirm()
    physical=pd.read_csv(OUT/"direct-windows.csv.gz")
    ref=pd.read_csv(OUT.parent/"references/DY-cross-scores.csv")
    seed_scores=pd.read_csv(OUT/"seed-scores.csv")
    diffs={}
    for method,reference in [("C0","C0"),("DY600","SimpleRes")]:
        a=seed_scores.query("role=='confirmation' and method==@method").set_index("seed").mse.sort_index()
        z=ref[ref.method==reference].set_index("seed").mse.sort_index()
        err=np.max(abs(a-z))
        assert err<3e-10,(method,err)
        diffs[method]=err
    for family,method in [("primary","selected"),("extended","extended")]:
        pred=forecast(h[:12],42,family)
        torch.testing.assert_close(pred["base"],b[:12],rtol=0,atol=0)
        measured=(pred["forecast"]-y[:12]).square().mean((1,2,3,4)).cpu().numpy()
        q=physical.query("role=='confirmation' and method==@method and seed==42").groupby(["file","start"]).mse.mean()
        expected=[q.loc[(m["file"],m["start"])] for m in meta[:12]]
        np.testing.assert_allclose(expected,measured,rtol=2e-6)
        diffs[family]=float(np.max(abs(np.asarray(expected)-measured)))
    save(OUT/"verified.json",dict(max_mse_difference=diffs,checked_cases=12,
         native_bitwise=True,shape=list(pred["forecast"].shape)))
    print(diffs)


if __name__=="__main__":
    main()
