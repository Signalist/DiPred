"""Offline, fixed-centre 20-frame oracle diagnostic with equal-rank direction controls."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired
from causal_state import ResidualState, state_inputs
from direction_data import REFS, by_ref, device, prepare, subsets, tiles
from kinematics_data import digest
from strong_center import ANCHOR, centered

HERE = Path(__file__).resolve().parent
STATE = HERE.parent / "residual_state" / "strong_replicate"
PRIOR = HERE.parent / "direction_adaptation" / "screen" / "physical_leads.csv.gz"
ROLES = ("sim_validation", "source_selection", "valid")
IDS = ["role", "domain", "file", "member", "origin", "rate"]
LIBRARY = ("older_H", "fforma6", "empirical", "persistence", "past_mean", "strong_direct", "ordinary_ridge")
COMPARISONS = ("aligned", "spatial", "time_reversed", "history")


def dot(left, right):
    return (left * right).mean((1, 4), keepdim=True)


def norm(field):
    return dot(field, field).clamp_min(0).sqrt()


def projected(direction, space):
    result = direction
    for _ in range(2):
        for q in space:
            result = result - q * dot(q, result)
    size = norm(result)
    good = size > torch.maximum(norm(direction)*1e-4, direction.new_tensor(2e-7))
    return result / size.clamp_min(2e-7) * good, good


def score(residual, innovation, effect, proposals, scale):
    inner = dot(residual, innovation)
    a = inner.clamp(-scale, scale)
    first = a * innovation
    directions = {k: projected(v, effect+[innovation]) for k, v in proposals.items()}
    common = torch.stack([flag for _, flag in directions.values()]).all(0)
    answer = dict(fixed=residual, native_rank1=residual-first)
    for name, (axis, _) in directions.items():
        axis = axis*common
        c = dot(residual, axis).clamp(-scale, scale)
        answer[name] = residual-first-c*axis
    return answer, common.float().mean((1, 2, 3, 4))


def traces(meta, center, forecasts, active):
    result = []
    for arm, error in forecasts.items():
        mean = error.mean(1, keepdim=True)
        mse, dyn, offset = [z.square().mean((2, 3, 4)) for z in (error, error-mean, mean)]
        lag1 = error.diff(dim=1).square().mean((1, 2, 3, 4))
        lag4 = (error[:, 4:]-error[:, :-4]).square().mean((1, 2, 3, 4))
        for i, rec in enumerate(meta):
            row = dict(rec, center=center, arm=arm, rank2_active=active[i].item(), lag1=lag1[i].item(),
                       lag4=lag4[i].item(), mean_field=offset[i,0].item())
            result.extend(dict(row, lead=lead+1, mse=a, dynamic=b)
                          for lead, (a,b) in enumerate(zip(mse[i].tolist(),dyn[i].tolist())))
    return result


def forecast_scope(raw, state, ids, pack, sl):
    labels = pack["meta"][sl]
    t = {k: pack[k][sl].cuda() for k in ("h","y","mag","odd","u","unit")}
    refs = {k: tiles(v) for k,v in by_ref(raw["refs"][ids].cuda()).items() if k != "linear"}
    X = tiles(raw["x"][ids].cuda())
    H = t["h"]
    proposed = H+state(*state_inputs(t,slice(None),"state_carry"))
    truth = t["y"]
    scale = t["unit"][:, :1, :, :, None]
    shift = X[:, -1:] - X[:, -5:-4]
    rows = []
    for name, center in (("ordinary_logit",refs["ordinary_logit"]),("strong_state",proposed)):
        history = [H-center] + [refs[k]-center for k in LIBRARY]
        space = []
        for p in history:
            space.append(projected(p, space)[0])
        native = refs["native"]-center
        # Derivative of the forecast innovation. The first lead is kept at its issued location.
        tendency = (native-torch.cat((native[:, :1],native[:, :-1]),1))
        u, _ = projected(native,space)
        shapes = dict(aligned=tendency, spatial=tendency.roll((1,2),dims=(2,3)),
                      time_reversed=tendency.flip((1,)), history=shift.expand_as(native))
        result, active = score(truth-center, u, space, shapes, scale)
        rows.extend(traces(labels,name,result,active))
    return rows


@torch.inference_mode()
def run():
    device()
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    path = STATE/"state_carry_42_1800.pt"
    w = torch.load(path,map_location="cpu")
    model = ResidualState(w["width"],"state_carry").cuda().eval().requires_grad_(False)
    model.load_state_dict(w["weight"])
    rows = []
    for role in ROLES:
        raw = prepare(role)
        actual = centered(role)
        use = subsets(raw,role)
        assert [raw["meta"][i] for i in use] == actual["meta"]
        for i in range(0,len(use),16):
            j = slice(i,i+16)
            rows.extend(forecast_scope(raw,model,use[j],actual,j))
        print(role,len(use),flush=True)
    data = pd.DataFrame(rows)
    assert not data.duplicated(IDS+["center","arm","lead"]).any()
    primary = pd.read_csv(PRIOR,usecols=IDS+["arm","lead","seed","mse"]).query(
        "seed == 42 and arm in ['ordinary_logit','strong_state']")
    keys = IDS + ["lead","center"]
    comp = data.query("arm == 'fixed'").merge(primary.rename(columns={"arm":"center"}),on=keys,
        validate="one_to_one",suffixes=("_current","_registered"))
    assert len(comp)==len(primary)
    np.testing.assert_allclose(comp.mse_current,comp.mse_registered,atol=3.5e-7,rtol=7e-4)
    data.to_csv(HERE/"physical_leads.csv.gz",index=False)
    files = data.groupby(["role","domain","file","rate","arm","center"])[["mse","dynamic","lag1",
                     "lag4","mean_field","rank2_active"]].mean().reset_index()
    files.to_csv(HERE/"files.csv",index=False)
    result = []
    for center,scores in files.groupby("center"):
        for domain,scope in [("all_source",scores),*list(scores.groupby("domain"))]:
            for view in ("native_rank1",*COMPARISONS):
                for ref in ("fixed","native_rank1","spatial","time_reversed","history"):
                    if ref == view:
                        continue
                    for metric in ("mse","dynamic","lag1","lag4"):
                        report = paired(scope,metric,"arm",view,ref)
                        result.append(dict(center=center,domain=domain,arm=view,reference=ref,metric=metric,**report))
    pd.DataFrame(result).to_csv(HERE/"paired.csv",index=False)
    identity = dict(roles=ROLES,raw_windows=len(primary)//40,anchor=digest(ANCHOR),state=digest(path),
        prior_receipt=digest(PRIOR),code=digest(Path(__file__)),oracle_only=True,new_native_calls=0,
        largest_score_numerical_gap=float((comp.mse_current-comp.mse_registered).abs().max()))
    (HERE/"score.json").write_text(json.dumps(identity,indent=2)+"\n")


if __name__ == "__main__":
    run()
