"""Keep frozen point forecasts and observed-only state inputs bound to their original windows."""

import json
import os
from pathlib import Path

import pandas as pd
import torch

from data import HERE as PRIOR, PANELS, read as upstream
from episode_data import Support
from fit_material import set_device
from history_basis import native_defaults
from kinematics_data import digest
from projected_phase import short_issues
from screen import legal_prediction
from smoothing_scope import filters

HERE = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("DIPRED_CYLINDER_STATE_CACHE","/tmp/dipred-cylinder-state-v1"))
BASE = "spatial_midpoint"
HISTORY = "spatial_history"
ID = ("panel","role","domain","file","origin","boundary","member","rate")
BINDINGS = ("midpoint","history_endpoint","native_endpoint","native","simple_refit","prior_final",
            "empirical","fforma6","ordinary_logit","strong_state_history","persistence","past_mean")


def previous_weights():
    name = PRIOR/"smoothing_scope/receipt.json"
    receipt = json.loads(name.read_text())
    assert receipt["code"]==digest(PRIOR/"smoothing_scope.py")
    return {arm:{int(r):torch.as_tensor(v["space"],device="cuda",dtype=torch.float64)
                 for r,v in receipt["weights"][arm].items()} for arm in ("midpoint","history_endpoint")}


def spatial_point(x, anchor, index, weight, alternate=None):
    candidates,feat = filters(x,anchor,index,alternate)
    return legal_prediction(anchor,candidates["space"],feat,index.rate,weight)


def fixed_forecasts(known, index, weights, helper):
    x = known["x"]
    h = spatial_point(x,known["history_endpoint"],index,weights["history_endpoint"])
    m = spatial_point(x,known["midpoint"],index,weights["midpoint"],known["native"])
    native_defaults()
    hindcast = torch.cat([short_issues(a.contiguous(),helper) for a in x.split(24)],dim=0)
    return {BASE:m,HISTORY:h,"hindcast":hindcast}


def assert_previous(bank, meta, expected):
    observed = meta[list(ID)].copy()
    checks = {}
    for arm,label in ((BASE,"midpoint_space"),(HISTORY,"history_endpoint_space")):
        mse = (bank[arm]-bank["y"]).square().mean((1,3,4)).cpu().numpy()
        stats = pd.concat([observed,pd.DataFrame(mse,columns=range(1,21))],axis=1)
        long = stats.melt(id_vars=list(ID),var_name="lead",value_name="now")
        old = expected[expected.arm.eq(label)][[*ID,"lead","mse"]]
        both = long.merge(old,on=[*ID,"lead"],validate="one_to_one")
        assert len(both)==len(long)
        deviation = (both.now-both.mse).abs().max()
        assert deviation<5e-8
        checks[arm]=float(deviation)
    return checks


def make():
    set_device()
    CACHE.mkdir(exist_ok=True,parents=True)
    expected = pd.read_csv(PRIOR/"smoothing_scope/physical_leads.csv.gz")
    teacher = previous_weights()
    support = Support()
    info = {}
    for panel,bank,idx in upstream():
        bank.update(fixed_forecasts({k:v for k,v in bank.items() if k!="y"},idx,teacher,support))
        checks = assert_previous(bank,idx,expected) if panel!="fit" else {}
        actual = ("x","y",*BINDINGS,BASE,HISTORY,"hindcast")
        payload = {key:bank[key].cpu().clone() for key in actual}
        path = CACHE/f"{panel}.pt"
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        torch.save(dict(fields=payload,rows=idx.to_dict("records")),tmp)
        tmp.replace(path)
        info[panel] = dict(cache=digest(path),windows=len(idx),original_files=idx.file.nunique(),
                           previous_lead_mse_max_abs=checks)
        print(panel,len(idx),"frozen windows",flush=True)
    proof = dict(code=digest(Path(__file__)),forecast_identity=digest(PRIOR/"data_receipt.json"),
                 previous_spatial_weights=digest(PRIOR/"smoothing_scope/receipt.json"),
                 previous_spatial_leads=digest(PRIOR/"smoothing_scope/physical_leads.csv.gz"),
                 budgets=dict(native_calls=0),roles=info,independent_confirmation_opened=0)
    (HERE/"data_receipt.json").write_text(json.dumps(proof,indent=2)+"\n")


def read():
    path = HERE/"data_receipt.json"
    manifest = json.loads(path.read_text())
    assert manifest["code"]==digest(Path(__file__))
    assert manifest["previous_spatial_weights"]==digest(PRIOR/"smoothing_scope/receipt.json")
    for panel in PANELS:
        name = CACHE/f"{panel}.pt"
        assert digest(name)==manifest["roles"][panel]["cache"]
        saved = torch.load(name,map_location="cpu",weights_only=False)
        yield panel,{k:v.cuda() for k,v in saved["fields"].items()},pd.DataFrame(saved["rows"])


if __name__ == "__main__":
    make()
