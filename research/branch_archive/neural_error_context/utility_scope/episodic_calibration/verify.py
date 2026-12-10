"""Verify the preregistered grouping, physical curve receipts, and issued observations."""
import gzip
import hashlib
import json

import numpy as np
import pandas as pd
from PIL import Image

from calibrator import ARMS as META
from fit_probe import retained
from fit_proposal import FOLDS,SCOPES,location
from fit_robust import ARMS as RISK
from horizon_model import ARMS as HORIZON
from kinematics_data import digest
from readout_data import FIT, VALID, cache_identity
from score_directions import IDS,PRIOR
from support_data import HERE


def read(p):
    return json.loads(p.read_text())


def matched_sources(path,manifest,scope):
    train=pd.read_csv(path/"train_rows.csv.gz")
    val=pd.read_csv(path/"validation_rows.csv.gz")
    assert np.array_equal(retained(train,scope),np.flatnonzero(train.retained))
    assert np.array_equal(retained(val,scope),np.flatnonzero(val.retained))
    assert manifest["train"]==int(train.retained.sum())
    assert manifest["validation"]==int(val.retained.sum())
    assert all(train[train.retained].groupby(["domain","file"]).fold.nunique()==1)
    assert all(train[train.retained].groupby(["domain","group"]).fold.nunique()==1)
    disk=path/"projection_coefficients.npz"
    assert manifest["coefficients_sha"]==digest(disk)
    p=np.load(disk)
    assert np.isfinite(p["train"][train.retained]).all()
    assert np.isnan(p["train"][~train.retained]).all()
    assert len(p["validation"])==372 and np.isfinite(p["validation"]).all()
    assert digest(HERE.parent/manifest["final_path"])==manifest["final_sha"]
    return train.groupby(["domain","role","rate","fold"]).size()


def score_bundle(path,arms):
    x=pd.read_csv(path/"physical_leads.csv.gz",low_memory=False)
    key=IDS+["seed","arm"]
    assert set(x.arm)==set(arms)
    assert not x.duplicated(key+["lead"]).any()
    assert x.lead.between(1,20).all() and (x.groupby(key).lead.size()==20).all()
    assert x.mse.notna().all() and x.mse.ge(0).all()
    q=x.groupby(key)[["mse","mean_field","dynamic"]].mean()
    np.testing.assert_allclose(q.mse,q.mean_field+q.dynamic,atol=2e-10,rtol=5e-6)
    score=read(path/"scores.json")
    assert score["prior"]==digest(PRIOR) and score["new_native_calls"]==0
    return len(x),score


def train_log(path,steps):
    t=pd.read_csv(path)
    assert len(t)==steps+1 and t.step.iloc[-1]==steps
    assert t.grad.iloc[:-1].notna().all()
    assert np.isfinite(t.selection.dropna()).all()
    return t


def version(name,archived):
    return {digest(HERE/name),hashlib.sha256(gzip.decompress((HERE/archived).read_bytes())).hexdigest()}


def audit():
    seen=0
    curves=0
    stored={r:cache_identity(r) for r in FIT+VALID}
    proposals=version("fit_proposal.py","fit_proposal_blocked_snapshot.py.gz")
    fitters=version("fit_calibrator.py","fit_calibrator_selected_snapshot.py.gz")
    scorers=version("score_calibrator.py","score_calibrator_blocked_snapshot.py.gz")
    for scope in SCOPES:
        folds=[]
        frozen=[]
        for design in ("blocked","interleaved"):
            src=location("proposal",scope,42,design)
            manifest=read(src/"identity.json")
            assert manifest["data"]==stored and manifest["code"] in proposals
            folds.append(matched_sources(src,manifest,scope))
            frozen.append(manifest["final_sha"])
            for n in range(FOLDS):
                d=manifest["folds"][str(n)]
                assert d["sha"]==digest(src/f"fold{n}.pt")
                assert d["fit"]+d["holdout"]==manifest["train"]
                seen+=1
            if manifest["final_augmented_fit"]:
                seen+=1
            dst=location("fit",scope,42,design)
            all_arms=("frozen_center","original_proposal","global_oof")+META
            a,primary=score_bundle(dst,all_arms)
            b,terminal=score_bundle(dst/"terminal",all_arms)
            assert primary["scorer"] in scorers and terminal["scorer"] in scorers
            curves+=a+b
            samplers=set()
            for arm in META:
                name=dst/f"{arm}.pt"
                identity=read(name.with_suffix(".json"))
                tfile=dst/f"{arm}_terminal.pt"
                assert digest(name)==identity["weights"]==primary["models"][arm]
                assert digest(tfile)==read(tfile.with_suffix(".json"))["weights"]==terminal["models"][arm]
                assert identity["fit_code"] in fitters
                assert identity["oof"]==digest(src/"identity.json")
                samplers.add(identity["sampler"])
                trace=train_log(dst/f"{arm}_training.csv",900)
                assert trace.body_grad.iloc[1:6].max()>0
                assert trace.gain_native.iloc[0]==trace.gain_derivative.iloc[0]==1.
                if design=="blocked":
                    train_log(dst/f"{arm}_terminal_training.csv",900)
                seen+=2 if design=="blocked" else 1
            assert len(samplers)==1
        pd.testing.assert_series_equal(*folds)
        assert frozen[0]==frozen[1]
        for seed in ((42,7,109) if scope=="cylinder_high" else (42,)):
            p=HERE/f"horizon_{scope}_{seed}"
            n,meta=score_bundle(p,("frozen_center","original_proposal")+HORIZON)
            curves+=n
            hashes=set()
            for arm in HORIZON:
                h=p/f"{arm}.pt"
                t=read(h.with_suffix(".json"))
                assert digest(h)==t["sha"]==meta["models"][arm]
                hashes.add(t["sampler"])
                log=train_log(p/f"{arm}_training.csv",1200)
                assert log.amplitude.iloc[0]==0 and log.body_grad.iloc[1:6].max()>0
                seen+=1
            assert len(hashes)==1
        p=HERE/f"robust_{scope}_42"
        n,meta=score_bundle(p,("frozen_center","original_proposal")+RISK)
        curves+=n
        hashes=set()
        for arm in RISK:
            h=p/f"{arm}.pt"
            t=read(h.with_suffix(".json"))
            assert digest(h)==t["weight"]==meta["models"][arm]
            hashes.add(t["sampler"])
            log=train_log(p/f"{arm}_training.csv",1200)
            assert log.energy.iloc[0]==0 and log.state_grad.iloc[1:6].max()>0
            seen+=1
        assert len(hashes)==1
    figures=list(HERE.rglob("*.png"))
    for figure in figures:
        with Image.open(figure) as im:
            assert im.width*2==im.height*5
    p=pd.read_csv(HERE/"issue_audit.csv")
    assert (p.single_native_denoises==4).all() and p.visibility_boundary_verified.all()
    assert len(figures)==56 and curves==959760 and seen==90
    print(f"Verified {seen} training runs, {curves} physical lead scores, and {len(figures)} actual-lead figures.")


if __name__=="__main__":
    audit()
