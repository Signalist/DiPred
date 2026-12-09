"""Join exact held windows to the retained higher-budget measured competitors."""

from pathlib import Path

import numpy as np
import pandas as pd

from fit_phase import GZIP, save, trusted
from score_innovation_assay import files
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp

import strong_measured as ref


HERE=Path(__file__).resolve().parent
OUT=HERE/"measured_competitors"
HIDDEN=ref.PREVIOUS/"native_hidden_crosslead"/"fits"
EXPANDED=ref.PREVIOUS/"measured_source_transfer"/"measured_fit"
KEYS=["scope","group","file","rate","origin","boundary","lead","seed"]
SCORES=("mse","first","early5","late5","dynamic","mean_field","lag1","lag4")


def match(left,prior,names,step,scope):
    prev=prior[prior.scope.eq(scope)&prior.checkpoint.eq(step)&prior.arm.isin(names)]
    d=left.merge(prev,on=KEYS,validate="one_to_many")
    assert len(d)==len(prev)==len(left)*len(names)
    d["arm"]=d.arm.replace(names)
    assert pd.to_numeric(d.area).eq(1).all()
    return d


def run():
    base=HERE/"strong_measured"/"replication"
    trusted(base,"leads.csv.gz")
    original=pd.read_csv(base/"leads.csv.gz",low_memory=False)
    p=original[original.checkpoint.eq(384)].copy()
    contributions=[p]
    archival={}
    for seed in (42,7,109):
        q=p[p.seed.eq(seed)&p.arm.eq("direct_raw")]
        a=EXPANDED/str(seed)
        trusted(a,"physical_leads.csv.gz")
        prior=pd.read_csv(a/"physical_leads.csv.gz",low_memory=False)
        # Identical Native risks in the exact window condition audit the source and target protocol.
        shadow=prior[prior.arm.eq("native")&prior.checkpoint.eq(0)].merge(
            p[p.seed.eq(seed)&p.arm.eq("native")],on=KEYS,validate="one_to_one")
        assert len(shadow)==len(q)
        np.testing.assert_allclose(shadow.mse_x,shadow.mse_y,atol=2e-9,rtol=5e-6)
        h=HIDDEN/f"measured_{seed}"
        trusted(h,"physical_leads.csv.gz")
        hidden=pd.read_csv(h/"physical_leads.csv.gz",low_memory=False)
        original_scope=q[q.scope.eq("measured_original")][KEYS]
        contributions.append(match(original_scope,hidden,
                                   {"hidden_aligned":"published_hidden_recurrent"},960,"measured_original"))
        for scope in ("measured_original","measured_expanded"):
            k=q[q.scope.eq(scope)][KEYS]
            fitted=match(k,prior,{"expanded_motion":"published_expanded_motion"},480,scope)
            contributions.append(fitted)
        archival[str(seed)]=dict(hidden=filestamp(h/"receipt.json"),direct=filestamp(a/"receipt.json"))
    out=pd.concat(contributions,ignore_index=True)
    assert not out.duplicated(KEYS+["arm"]).any()
    peaks=[]
    for name,q in out.groupby("scope"):
        for selected,group in ((0,q),*q.groupby("seed")):
            v=files(group,["arm"],SCORES)
            for metric in SCORES:
                matrix=v[metric].unstack("arm")
                for arm in ref.MODES:
                    for benchmark in ("published_hidden_recurrent","published_expanded_motion","mixed_direct_motion"):
                        if benchmark in matrix:
                            peaks.append(dict(scope=name,seed=selected,metric=metric,arm=arm,reference=benchmark,
                                              **boot(matrix[[arm,benchmark]],gain)))
    OUT.mkdir(exist_ok=True)
    out.to_csv(OUT/"leads.csv.gz",compression=GZIP,index=False)
    results=pd.DataFrame(peaks)
    results.to_csv(OUT/"paired.csv",index=False)
    save(OUT,code=filestamp(__file__),source=archival,base=filestamp(base/"receipt.json"),
         new_native_denoises=0,new_confirmation_opened=0,optimizer_updates=0)
    print(results.query('metric=="mse" and seed==0').round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
