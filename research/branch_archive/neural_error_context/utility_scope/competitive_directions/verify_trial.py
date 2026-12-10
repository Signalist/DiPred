"""Check registered controls, scoring provenance, held train counts and all physical lead rows."""
import gzip
import hashlib
import json

import numpy as np
import pandas as pd
from PIL import Image

from kinematics_data import digest
from readout_data import CENTERS, FIT, VALID, cache_identity
from score_directions import COMPARISONS,HERE,IDS,PRIOR


def read(p):
    return json.loads(p.read_text())


def score(path,centers,arms):
    x = pd.read_csv(path/"physical_leads.csv.gz")
    assert set(x.center)==set(centers) and set(x.arm)==set(arms)
    keys=IDS+["center","arm"]
    assert not x.duplicated(keys+["lead"]).any()
    assert x.lead.between(1,20).all() and (x.groupby(keys).lead.size()==20).all()
    risk=x.groupby(keys).mse.mean()
    np.testing.assert_allclose(risk,x.groupby(keys).dynamic.mean()+x.groupby(keys).mean_field.first(),
                               rtol=5e-6,atol=3e-10)
    assert np.isfinite(risk).all()
    return len(x)


def run():
    recorded = {r:cache_identity(r) for r in FIT + VALID}
    archived = hashlib.sha256(gzip.decompress((HERE/"score_readout_seed42_snapshot.py.gz").read_bytes())).hexdigest()
    known = (archived,digest(HERE/"score_readout.py"))
    prior = digest(PRIOR)
    oracle = read(HERE/"score.json")
    assert oracle["oracle_only"] and oracle["new_native_calls"]==0
    assert oracle["prior_receipt"]==prior and oracle["code"]==digest(HERE/"score_directions.py")
    lead_count = score(HERE,CENTERS,("fixed","native_rank1")+COMPARISONS)
    fitted = 0
    for fit in ("all","cylinder_high"):
        folder=HERE/f"fit_{fit}"
        expect=(2199,372) if fit=="all" else (2087,356)
        for seed in (42,7,109):
            evaluation=folder if seed==42 else HERE/f"score_{fit}_seed{seed}"
            centers=CENTERS if seed==42 else ("strong_state",)
            s=read(evaluation/"score.json")
            assert s["source_references"]==prior and s["score_code"] in known
            assert s["oracle_target_not_input"] and s["new_native_denoises"]==0
            for center in centers:
                draws=set()
                for arm in COMPARISONS:
                    name=f"{center}_{arm}_{seed}_1200"
                    path=folder/(name+".pt")
                    record=read(path.with_suffix(".json"))
                    assert record["code"]==digest(HERE/"fit_readout.py")
                    assert record["fit"]==expect[0] and record["validation"]==expect[1]
                    assert record["scope"]==fit and record["datasets"]==recorded
                    assert digest(path)==record["weights"]==s["models"][str((center,arm))]
                    log=pd.read_csv(folder/(name+"_training.csv"))
                    assert len(log)==1201 and log.coefficient_rms.iloc[0]==0
                    assert log.first_gradient.iloc[1:6].max()>0
                    draws.add(record["sampler"])
                    fitted+=1
                assert len(draws)==1
            lead_count+=score(evaluation,centers,COMPARISONS)
    pictures=list((HERE/"fit_all").glob("*.png"))
    assert len(pictures)==8
    for path in pictures:
        with Image.open(path) as image:
            assert image.width*2==image.height*5
    issue=pd.read_csv(HERE/"issue_audit.csv")
    assert set(issue.center)==set(CENTERS) and (issue.denoises_single==4).all()
    assert (issue.relative_batch_mse_drift<.003).all()
    sign = read(HERE/"sign_diagnostic.json")
    assert sign["truth_only"] and sign["new_native_calls"]==0
    assert sign["code"]==digest(HERE/"diagnose_sign.py")
    signs=pd.read_csv(HERE/"sign_diagnostic_leads.csv.gz")
    key=IDS+["fit_scope","seed","arm"]
    assert not signs.duplicated(key+["lead"]).any()
    assert signs.lead.between(1,20).all() and (signs.groupby(key).lead.size()==20).all()
    assert len(signs)==33600 and set(signs.seed)=={42,7,109}
    lead_count+=len(signs)
    assert fitted==32
    print(f"Verified {fitted} readouts, {lead_count} physical lead scores, and {len(pictures)} actual-lead figures.")


if __name__ == "__main__":
    run()
