"""Validate actual forecast pairing, physical identities and full lead coverage."""

import json

from PIL import Image
import numpy as np
import pandas as pd

from fit_phase import trusted
from ladder import CENTERS, HERE, OUT, PAIRS, SEEDS
from stage_refinement_fields import filestamp


def parity(c,baseline):
    ref=pd.read_csv(baseline)
    existing={"native":"native","simple":"simple_refit","blend":"fixed_half","calibrated":"two_band_scale"}
    for a,b in existing.items():
        p=c[(c.center==a)&(c.variant=="signed")]
        q=ref[ref.arm.eq(b)].copy()
        assert len(q)>0
        if "checkpoint" in q:
            q=q[q.checkpoint.eq(144)]
        keys=["file","origin","seed","lead"]
        if "input_sha256" in p and "input_sha256" in q:
            keys.append("input_sha256")
        line=p.merge(q,on=keys,validate="one_to_one")
        assert len(line)==len(q)
        np.testing.assert_allclose(line.base_mse,line.mse_y,rtol=7e-6,atol=6e-9)


def identities(risk,transport):
    c=risk[risk.variant.isin(("signed","shifted"))]
    np.testing.assert_allclose(c.full_rms,c.cap,rtol=7e-6,atol=4e-9)
    np.testing.assert_allclose(risk.mse,risk.base_mse-risk.utility,rtol=6e-6,atol=1e-8)
    np.testing.assert_allclose(transport.center_effect+transport.action_effect,transport.total_delta,rtol=4e-6,atol=8e-10)
    np.testing.assert_allclose(transport.center_effect,-transport.same_action_dot_a-transport.same_action_dot_b,
                               rtol=5e-5,atol=4e-9)
    assert set(risk.center)==set(CENTERS)
    assert set(zip(transport.from_center,transport.to_center))==set(PAIRS)


def run():
    notes=list(OUT.rglob("receipt.json"))
    for item in notes:
        x=json.loads(item.read_text())
        assert not x["new_native_denoises"] and not x["new_confirmation_opened"]
        for k,v in x["products"].items():
            assert filestamp(item.parent/k)==v
    count={}
    fold_counts={}
    for s in SEEDS:
        for j in range(4):
            loc=OUT/str(s)/str(j)
            note=trusted(loc,"lead_risk.csv.gz")
            assert note["code"]==filestamp(HERE/"ladder.py")
            p=pd.read_csv(loc/"lead_risk.csv.gz")
            q=pd.read_csv(loc/"lead_decomposition.csv.gz")
            count[s]=count.get(s,0)+note["n_windows"]
            fold_counts[j]=note["n_windows"]
            assert len(p)==note["n_windows"]*20*19
            identities(p,q)
            assert set(p.area)=={1.}
    base=HERE.parent.parent/"fixed_blend_residual"
    loc=OUT/"poitiers"
    verified=json.loads((loc/"score"/"receipt.json").read_text())
    assert verified["issued"]==filestamp(loc/"receipt.json")
    assert not json.loads((loc/"receipt.json").read_text())["future_labels_opened"]
    old=pd.read_csv(loc/"score"/"lead_risk.csv.gz")
    parity(old,base/"poitiers"/"physical_leads.csv.gz")
    identities(old,pd.read_csv(loc/"score"/"lead_decomposition.csv.gz"))
    assert len(old)==len(SEEDS)*35*20*19
    assert count=={s:96 for s in SEEDS}
    curve=pd.read_csv(OUT/"figures"/"curves.csv")
    assert curve.groupby(["scope","center","variant"]).lead.nunique().eq(20).all()
    images=list((OUT/"figures").glob("*.png"))
    assert len(images)==4 and all(Image.open(z).size==(1500,600) for z in images)
    d=dict(centers=list(CENTERS),pairs=len(PAIRS),seeds=list(SEEDS),fold_windows=fold_counts,
           held_windows_per_seed=96,old_masked_windows=35,lead_figures=len(images),receipts_checked=len(notes),
           new_native_denoises=0,new_confirmation_opened=0,old_parity=True,
           code={k:filestamp(HERE/k) for k in ("ladder.py","score_ladder.py","verify_ladder.py")})
    (HERE/"verification.json").write_text(json.dumps(d,indent=2,sort_keys=True)+"\n")
    print(json.dumps(d,sort_keys=True))


if __name__=="__main__":
    run()
