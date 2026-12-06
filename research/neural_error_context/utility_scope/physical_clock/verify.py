"""Check cohort identity, physical lead scores, trained weights and issue receipts."""
import gzip
import hashlib
import json

import numpy as np
import pandas as pd
from PIL import Image

from phase_inputs import MISPAIRED_SUPPORT,NO_SUPPORT
from clock_data import ARMS as CLOCK
from kinematics_data import digest
from phase_data import ARMS as PHASE
from score_directions import IDS,PRIOR
from shared_directions import HERE,SCOPES


def read(path):
    return json.loads(path.read_text())


def phase_version(name,*archives):
    versions={digest(HERE/name)}
    for archive in archives:
        contents=gzip.decompress((HERE/archive).read_bytes())
        versions.add(hashlib.sha256(contents).hexdigest())
    return versions


def observations():
    geo=pd.read_csv(HERE/"matched_geometry.csv")
    assert len(geo)==512
    subset=geo[geo.center.eq("strong_state")&geo.fit_scope.eq("all")&geo.seed.eq(42)]
    assert len(subset)==120 and subset.groupby(["domain","file"]).boundary.nunique().eq(4).all()
    d=pd.read_csv(HERE/"matched_leads.csv.gz")
    key=["center","fit_scope","seed","domain","file","boundary","member_rate","arm"]
    assert not d.duplicated(key+["shared_lead"]).any()
    assert (d.groupby(key).shared_lead.size()==10).all() and d.shared_lead.between(1,10).all()
    assert d.mse.ge(0).all()
    assert np.allclose(d.physical_lead_time,2*d.dt*d.shared_lead,rtol=0,atol=1e-8)
    receipt=read(HERE/"direction_receipt.json")
    assert receipt["new_native_calls"]==0 and receipt["paired_windows"]==240
    assert receipt["code"]==digest(HERE/"shared_directions.py") and receipt["prior"]==digest(PRIOR)
    return len(d)


def field(path,keys):
    d=pd.read_csv(path,low_memory=False)
    assert not d.duplicated(keys+["lead"]).any() and d.lead.between(1,20).all()
    assert d.mse.ge(0).all() and np.isfinite(d.mse).all()
    g=d.groupby(keys)
    assert g.lead.size().eq(20).all()
    v=g[["mse","dynamic","mean_field"]].mean()
    np.testing.assert_allclose(v.mse,v.dynamic+v.mean_field,rtol=1e-5,atol=2e-10)
    return len(d)


def head(folder,arm,receipt,fit_versions,scope):
    model=folder/f"{arm}.pt"
    saved=read(model.with_suffix(".json"))
    weights=receipt.get("weights",receipt.get("models"))
    assert digest(model)==weights[arm]==saved.get("sha",saved.get("weights"))
    assert saved["fitter"] in fit_versions
    assert saved["train"]==(2199 if scope=="all" else 2087)
    assert saved["validation"]==(372 if scope=="all" else 356)
    stats=pd.read_csv(folder/f"{arm}_training.csv")
    amplitude="amplitude" if "amplitude" in stats else "coef_rms"
    assert stats[amplitude].iloc[0]==0 and stats.body_grad.iloc[1:6].max()>0 and len(stats)==1201
    return saved["sampler"]


def scores(folder,scorer_versions):
    receipt=read(folder/"scores.json")
    count=field(folder/"physical_leads.csv.gz",IDS+["seed","arm"])
    assert count==receipt["physical_rows"]
    assert receipt["native_calls"]==0
    assert receipt.get("prior",receipt.get("refs"))==digest(PRIOR)
    assert receipt["scorer"] in scorer_versions
    return receipt,count


def verify():
    common=observations()
    oracle=field(HERE/"spatial_oracle_leads.csv.gz",IDS+["seed","center","arm"])
    info=read(HERE/"spatial_oracle.json")
    assert info["rows"]==oracle==89280
    assert info["code"]==digest(HERE/"spatial_probe.py") and info["native_calls"]==0
    phase_fit=phase_version("train_phase.py","train_phase_initial_snapshot.py.gz",
                            "train_phase_no_support_snapshot.py.gz")
    phase_score=phase_version("score_phase.py","score_phase_initial_snapshot.py.gz",
                              "score_phase_no_support_snapshot.py.gz")
    leads=0; models=0
    for method,base in (("fit",CLOCK),("phase",PHASE)):
        for scope in SCOPES:
            seeds=(42,) if scope=="cylinder_low" else (42,7,109)
            for seed in seeds:
                folder=HERE/f"{method}_{scope}_{seed}"
                supports=method=="phase" and scope!="cylinder_low"
                arms=base+(NO_SUPPORT,) if supports else base
                fitter=phase_fit if method=="phase" else {digest(HERE/"train_clock.py")}
                scorer=phase_score if method=="phase" else {digest(HERE/"score_clock.py")}
                receipt,physical=scores(folder,scorer)
                seen={head(folder,arm,receipt,fitter,scope) for arm in arms}
                models+=len(arms)
                if supports:
                    supplemental,count=scores(folder/"support_pairing",scorer)
                    seen.add(head(folder,MISPAIRED_SUPPORT,supplemental,fitter,scope))
                    physical+=count
                    models+=1
                assert len(seen)==1
                leads+=physical
    plots=list(HERE.rglob("*.png"))
    for p in plots:
        with Image.open(p) as v:
            assert v.width*2==v.height*5
    audit=pd.read_csv(HERE/"issue_audit.csv")
    assert audit.denoises.eq(4).all() and audit.observed_clock_boundary.all()
    assert models==68 and leads==654720 and len(plots)==39
    print(f"Verified {models} heads, {leads} learned lead scores, "
          f"{common} matched and {oracle} offline lead scores, and {len(plots)} figures.")


if __name__=="__main__":
    verify()
