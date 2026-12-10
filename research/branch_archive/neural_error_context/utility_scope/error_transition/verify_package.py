"""Check offline diagnostics, matching, all-lead neural results and standalone issue evidence."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from audit_transitions import figures, verify_file
from kinematics_data import digest
from noise_span_probe import CACHE
from tangent_readout import ARMS, HERE, OUT


def obj(path):
    return json.loads(path.read_text())


def check():
    n=obj(HERE/"noise/receipt.json")
    assert n["scoring_code"]==digest(HERE/"noise_span_probe.py")
    assert digest(CACHE/n["offline_cache"])==n["offline_cache_sha"]
    assert (n["zero_identity_denoises"],n["offline_noise_denoises"],n["online_extra_native_denoises"])==(168,1008,0)
    assert n["zero_check_max_abs"]==0 and n["confirmation_opened"]==0 and n["future_read_only_after_offline_issue"]
    e=pd.read_csv(HERE/"noise/windows.csv.gz")
    assert len(e)==42*2*2*6 and e.extra_rank.eq(2).all()
    k=obj(HERE/"latent_tangent/receipt.json")
    assert k["identity"]["code"]==digest(HERE/"latent_tangent_probe.py")
    assert digest(CACHE/k["cache"])==k["cache_sha"]
    assert k["bitwise_primal"] and k["native_per_variant"]==4
    assert k["all_scored_primal_denoises"]==42*2*4 and k["confirmation_opened"]==0
    assert k["issue_window_checks"][0]["relative_l2"]<.035
    q=pd.read_csv(HERE/"latent_tangent/windows.csv.gz")
    assert len(q)==42*2*2*7 and np.isfinite(q[["mse","dynamic"]]).all().all()
    a=obj(HERE/"age/receipt.json")
    assert a["code"]==digest(HERE/"state_age.py") and a["offline_only"] and a["native_calls"]==0
    assert a["panels"]["canonical"]["original_issue_windows"]==240
    r=OUT/"42"
    h=obj(r/"receipt.json")
    assert h["code"]==digest(HERE/"tangent_readout.py") and h["fit_windows"]==[2199,90]
    assert h["no_distillation"] and h["theta_target_is_actual_velocity"] and h["confirmation_opened"]==0
    assert len({spec["parameters"] for spec in h["models"].values()})==1
    for arm in ARMS:
        v=h["models"][arm]
        assert v["weights"]==digest(r/f"{arm}.pt") and v["seed"]==42
        s=pd.read_csv(r/f"{arm}_training.csv")
        assert len(s)==v["updates"]==600 and np.isfinite(s.to_numpy()).all()
        assert s.increment.iloc[0]==0 and s.hidden_gradient.iloc[1:6].max()>0
    for name,amount in (("activity",42),("canonical",372)):
        p=r/name
        verify_file(p/"physical_leads.csv.gz",amount,[*ARMS,"fixed"],1,20)
        figures(p)
        assert set(h["panels"][name]["native"]["calls"].values())=={amount*4}
    t=pd.read_csv(r/"online.csv")
    assert len(t)==4 and t.native_denoises.eq(4).all() and t.windows.sum()==12
    print("Verified both offline caches, same-time age diagnostics, matched train budgets and observed-only neural replay.",flush=True)


if __name__=="__main__":
    check()
