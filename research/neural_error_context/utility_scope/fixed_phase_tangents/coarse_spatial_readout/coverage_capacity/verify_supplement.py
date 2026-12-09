"""Verify the coverage replication, signed-context contrasts and clock diagnostics."""

import json

import numpy as np
import pandas as pd

from fit_phase import trusted
from stage_refinement_fields import filestamp

from train_coverage import HERE, OUT


def check_fit(path):
    r=trusted(path,"train.csv")
    q=pd.read_csv(path/"train.csv")
    assert q["update"].tolist()==list(range(1,385))
    assert r["new_native_denoises"]==r["new_confirmation_opened"]==0
    assert q.loc[0,"energy"]==0 and q.loc[1,["encoder_gradient","cell_gradient","decoder_gradient"]].min()>0
    for step in (128,384):
        trusted(path,f"step{step}.pt")
    return r["updates"]


def run():
    replica=OUT/"replication"
    con=OUT/"error_context"
    clock=OUT/"clock_audit"
    result=trusted(replica,"paired.csv")
    assert result["seeds"]==[42,7,109] and result["code"]==filestamp(HERE/"replicate_coverage.py")
    sign=trusted(con,"paired.csv")
    assert sign["code"]==filestamp(HERE/"pooled_error.py")
    common=trusted(clock,"common_targets.csv.gz")
    assert common["code"]==filestamp(HERE/"audit_clock.py") and common["registered_pairs"]==26
    ci=pd.read_csv(clock/"common_targets.csv.gz")
    assert ci.groupby(["file","boundary","arm"]).seconds.nunique().eq(10).all()
    np.testing.assert_allclose(ci.cadence_average_risk,ci.mean_field_mse+ci.cadence_disagreement,rtol=1e-6,atol=5e-9)
    totals=dict(replication=0,context=0)
    keys=["file","group","origin","rate","boundary","lead","checkpoint"]
    for p in sorted(f for f in OUT.glob("*/leads.csv.gz") if f.parent.name.isdigit()):
        d=p.parent
        data=trusted(d,p.name)
        start=pd.read_csv(p).query('arm=="frozen_spatial"')
        g=data["held_group"]
        for seed in (7,109):
            f=replica/str(seed)/str(g)
            q=trusted(f,"slots.csv")
            assert q["data"]==filestamp(d/"receipt.json") and q["held_group"]==g and q["seed"]==seed
            draw=pd.read_csv(f/"slots.csv",header=None).to_numpy()
            n=data["training_windows"]["current"]
            assert draw.shape==(384,4) and (draw[:,:2]<n).all() and (draw[:,2:]>=n).all()
            assert draw.max()<data["training_windows"]["mixed"]
            totals["replication"]+=check_fit(f/"mixed_w16")
            new=pd.read_csv(f/"leads.csv.gz").query('arm=="frozen_spatial"')
            a=start.merge(new,on=keys,validate="one_to_one")
            assert len(a)==len(start)==len(new)
            np.testing.assert_allclose(a.mse_x,a.mse_y,rtol=8e-7,atol=2e-9)
        f=con/str(g)
        r=trusted(f,"leads.csv.gz")
        assert r["slots"]==filestamp(d/"slots_mixed.csv") and r["coverage"]==filestamp(d/"receipt.json")
        assert r["shared_scale"]==data["fold_scale"]
        for arm in ("signed_support","shifted_support"):
            totals["context"]+=check_fit(f/arm)
    assert totals=={"replication":5376,"context":5376}
    verification=dict(seed_count=3,held_groups=7,updates=totals,exact_shared_clock_pairs=26,
                      scripts={p:filestamp(HERE/p) for p in (
                          "replicate_coverage.py","pooled_error.py","audit_clock.py","verify_supplement.py")},
                      new_native_denoises=0,new_confirmation_opened=0)
    (HERE/"supplement_verification.json").write_text(json.dumps(verification,indent=2,sort_keys=True)+"\n")
    print(json.dumps(verification,indent=2,sort_keys=True))


if __name__=="__main__":
    run()
