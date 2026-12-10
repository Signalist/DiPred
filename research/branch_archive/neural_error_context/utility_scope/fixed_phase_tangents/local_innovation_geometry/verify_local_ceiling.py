"""Check the local ceiling against the published global-two geometric result."""

import json

import numpy as np
import pandas as pd

from fit_phase import trusted
from native_after_history import OUT as BEFORE
from run_phase import SEEDS
from stage_refinement_fields import filestamp

from local_ceiling import HERE, OUT, SCALED
from score_after_history import POINT_KEYS


def run():
    scores = trusted(OUT, "paired.csv")
    assert scores["code"] == filestamp(HERE/"local_ceiling.py")
    assert scores["protocol"] == filestamp(HERE/"PROTOCOL.md")
    assert scores["new_native_denoises"] == scores["new_confirmation_opened"] == 0
    raw, parity = [], []
    for path in sorted(OUT.rglob("leads.csv.gz")):
        r=trusted(path.parent,path.name)
        assert r["new_native_denoises"] == r["new_confirmation_opened"] == 0
        if r["fold"]=="archived":
            prev=BEFORE/r["scope"]/"score"
        else:
            prev=BEFORE/str(r["seed"])/str(r["fold"])
        assert r["baseline"] == filestamp(prev/"receipt.json")
        old=pd.read_csv(prev/"oracle.csv.gz")
        old=old[old.arm.eq("native_orthogonal") & old.seed.eq(r["seed"])]
        p=pd.read_csv(path)
        assert set(p.arm)==set(SCALED) and set(p.seed)=={r["seed"]}
        assert not p.duplicated(POINT_KEYS+["arm"]).any()
        assert p.groupby(POINT_KEYS).cap.nunique().eq(1).all()
        pair=p[p.arm.eq("global_two")].merge(old,on=POINT_KEYS,validate="one_to_one")
        assert len(pair) == len(old)
        keep=pair[pair.active]
        np.testing.assert_allclose(keep.reference_x,keep.reference_y,atol=5e-9,rtol=7e-6)
        np.testing.assert_allclose(keep.oracle_mse_x,keep.oracle_mse_y,atol=5e-9,rtol=7e-6)
        np.testing.assert_allclose(keep.cap_x,keep.cap_y,atol=4e-8,rtol=5e-6)
        parity.append(dict(scope=r["scope"],seed=r["seed"],fold=r["fold"],cover=len(keep)/len(pair)))
        raw.append(p)
    assert len(raw)==18
    q=pd.concat(raw)
    windows=q[POINT_KEYS[:-1]+["scope"]].drop_duplicates().groupby(["scope","seed"]).size().unstack()
    assert set(windows)==set(SEEDS)
    assert windows.loc["measured_original"].eq(64).all()
    assert windows.loc["measured_expanded"].eq(32).all()
    assert windows.loc["poitiers"].eq(35).all() and windows.loc["numeric"].eq(52).all()
    r=dict(seed_count=len(SEEDS),cohort_windows_per_seed=windows.iloc[:,0].to_dict(),
           physical_partitions=len(raw),global_two_reference_parity=True,minimum_paired_coverage=min(a["cover"] for a in parity),
           rank_six_arms=list(SCALED[:-1]),new_native_denoises=0,new_confirmation_opened=0,
           scripts={f:filestamp(HERE/f) for f in ("local_ceiling.py","verify_local_ceiling.py")})
    (HERE/"verification.json").write_text(json.dumps(r,indent=2,sort_keys=True)+"\n")
    print(json.dumps(r,indent=2,sort_keys=True))


if __name__=="__main__":
    run()
