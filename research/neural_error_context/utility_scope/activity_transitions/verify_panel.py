"""Verify outcome-blind pair selection, one-issue budgets and exact physical risks."""

import json

import numpy as np
import pandas as pd
from PIL import Image

from issue_panel import HERE, RESULT
from kinematics_data import digest
from utility_scope.activity_transitions.register import ACTIVITY_FLOOR, ACTIVITY_GAP, CLOCK_GAP, EXPANDED, REG, SOURCE


def read(path):
    return json.loads(path.read_text())


def selected():
    a = read(REG/"receipt.json")
    assert a["origins"]==digest(REG/"origins.csv") and a["code"]==digest(HERE/"register.py")
    assert a["measured_manifest"]==digest(SOURCE) and a["expanded_ledger"]==digest(EXPANDED)
    assert not a["future_velocities_read_for_registration"] and not a["forecasts_read_for_registration"]
    x = pd.read_csv(REG/"origins.csv",float_precision="round_trip")
    keys = ["phase","domain","role","file","member"]
    t = x[x.stratum.eq("transition")].merge(x[x.stratum.eq("stable")],on=keys+["pair"],validate="one_to_one")
    assert len(t)*2==len(x)==a["windows"]
    assert (t.origin_x-t.origin_y).abs().ge(40).all()
    assert (np.log((t.late_x+ACTIVITY_FLOOR)/(t.late_y+ACTIVITY_FLOOR))).abs().max()<=ACTIVITY_GAP
    assert (np.log(t.dt_x/t.dt_y)).abs().max()<=CLOCK_GAP
    for domain,g in t.groupby("domain"):
        assert g.change_x.ge(a["thresholds"][domain]["transition"]).all()
        assert g.change_y.le(a["thresholds"][domain]["stable"]).all()
    role = x.phase.eq("fit")
    assert set(zip(x[role].domain,x[role].file)).isdisjoint(zip(x[~role].domain,x[~role].file))
    assert set(x[role].history_sha).isdisjoint(x[~role].history_sha)
    return x,a


def verify():
    x,b = selected()
    run = read(RESULT/"issue.json")
    assert run["total_denoises"]==4*len(x) and run["denoises_per_window"]==4
    assert run["identity"]["origins"]==b["origins"]
    assert run["identity"]["code"]==digest(HERE/"issue_panel.py")
    assert run["forecasts_computed_before_target_reads"] and run["confirmed_original_files_opened"]==0
    r = read(RESULT/"score.json")
    assert r["code"]==digest(HERE/"score_panel.py") and r["panel_cache"]==run["cache_sha"]
    raw = pd.read_csv(RESULT/"physical_leads.csv.gz")
    assert len(raw)==r["rows"]
    key = ["pair","stratum","arm"]
    assert not raw.duplicated(key+["lead"]).any()
    assert raw.groupby(key).lead.agg(["size","min","max"]).eq([20,1,20]).all().all()
    t = raw.groupby(key)[["mse","dynamic","mean_field"]].mean()
    assert (t.mse-t.dynamic-t.mean_field).abs().max()<1e-7
    images = list(RESULT.glob("*.png"))
    assert len(images)==8
    for p in images:
        with Image.open(p) as image:
            assert image.width*2==5*image.height
    stamp = read(RESULT/"oracle.json")
    assert stamp["code"]==digest(HERE/"oracle_panel.py") and stamp["cache"]==run["cache_sha"]
    assert stamp["same_active_rank"] and stamp["window_mean_preserved"] and stamp["truth_for_oracle_scoring_only"]
    d = pd.read_csv(RESULT/"oracles.csv.gz")
    p = d.pivot(index=["pair","stratum","anchor","scale"],columns="basis",values=["mean_field","mse","mean_active_rank"])
    assert len(d)==stamp["computed_rows"]
    for a in ("history","native"):
        assert (p["mean_field"][a]-p["mean_field"]["zero"]).abs().max()<1e-7
        assert (p["mse"][a]-p["mse"]["zero"]).max()<1e-7
        assert p["mean_active_rank"][a].eq(p["mean_active_rank"]["zero"]).all()
    print("Verified frozen origin selection, equal-rank dynamic bounds and four denoises on every issue.")


if __name__=="__main__":
    verify()
