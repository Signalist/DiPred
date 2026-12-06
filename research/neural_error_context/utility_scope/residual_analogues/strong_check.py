"""Repeat the same analogue diagnosis on residuals of the frozen prior strong point."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analogue import ANCHOR, DOMAINS, GROUPS, OUT, REFERENCES, features, group_eval
from analyze_alignment import paired
from fit_material import METRICS, banks, set_device
from kinematics_data import digest

STRONG = "prior_final"


@torch.inference_mode()
def run():
    set_device()
    cache,index,_ = banks()
    meta = pd.concat([j.assign(split="fit" if i<2 else "development") for i,j in enumerate(index)],ignore_index=True)
    keep = meta.domain.isin(DOMAINS).to_numpy()
    meta = meta[keep].reset_index(drop=True)
    original = pd.read_csv(OUT/"windows.csv",low_memory=False)
    for col in ("domain","file","rate","member","origin","split"):
        assert meta[col].astype(str).equals(original[col].astype(str)),col
    meta["same_issue"] = original.same_issue
    bank = {k:torch.cat([p[k] for p in cache])[keep] for k in (*REFERENCES,"x","y","support")}
    src_fit = pd.factorize(meta.domain+"/"+meta.file)[0]
    base = features(bank)
    # The matching descriptors never read either direct center.
    switched = dict(bank, simple_refit=bank[STRONG], prior_final=bank[ANCHOR])
    result,angles,links,scale = [],[],[],[]
    for _,g in meta.groupby(["domain","rate"]):
        t=g[g.split.eq("fit")&~g.same_issue].index.to_numpy()
        u=g[g.split.eq("development")].index.to_numpy()
        if not len(u):
            continue
        assert set(src_fit[t]).isdisjoint(set(src_fit[u]))
        new=group_eval(switched,meta,t,u,base,src_fit)
        for out,value in zip((result,angles,links,scale),new):
            out.extend(value)
    source_links = pd.read_csv(OUT/"neighbors.csv.gz")
    recreated = pd.concat(links,ignore_index=True)
    pd.testing.assert_frame_equal(source_links,recreated)
    leads = pd.DataFrame(result)
    leads.arm = leads.arm.replace({STRONG:ANCHOR,ANCHOR:STRONG})
    out = OUT/"strong"
    out.mkdir(exist_ok=True)
    leads.to_csv(out/"physical_leads.csv.gz",index=False)
    pd.concat(angles,ignore_index=True).to_csv(out/"orientations.csv.gz",index=False)
    pd.DataFrame(scale).to_csv(out/"fit_scales.csv",index=False)
    physical = leads.assign(first=leads.mse.where(leads.lead.eq(1)),early5=leads.mse.where(leads.lead.le(5)),
                            late5=leads.mse.where(leads.lead.ge(16)))
    files = physical.groupby([*GROUPS,"file","role","arm"])[list(METRICS)].mean().reset_index()
    files.to_csv(out/"files.csv.gz",index=False)
    p,d = [],[]
    for key,g in files.groupby(list(GROUPS)):
        for mode in ("calibrated","equal","raw"):
            a="native_query_"+mode
            refs=(STRONG,ANCHOR,"native","ordinary_logit","strong_state_history","empirical","fforma6",
                  *[k+"_"+mode for k in ("activity","observed","history","displaced","unsigned")])
            for b in refs:
                for metric in ("mse","dynamic","first","early5","late5","lag1","lag4"):
                    est=paired(g[g.arm.isin((a,b))],metric,"arm",a,b)
                    p.append(dict(zip(GROUPS,key),arm=a,reference=b,metric=metric,**est))
    pd.DataFrame(p).to_csv(out/"paired.csv",index=False)
    files.groupby([*GROUPS,"arm"])[list(METRICS)].mean().to_csv(out/"absolute.csv")
    receipt=dict(code=digest(Path(__file__)),base_receipt=digest(OUT/"receipt.json"),
                 base_neighbors=digest(OUT/"neighbors.csv.gz"),neighbors_exactly_equal=True, physical_rows=len(leads),
                 strength_reference=STRONG, no_new_native_calls=True,confirmation_opened=0)
    (out/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print("Strong frozen point residuals scored on identical neighbors,",len(leads),"physical rows.")


if __name__ == "__main__":
    run()
