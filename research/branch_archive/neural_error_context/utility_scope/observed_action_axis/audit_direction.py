"""Test outside-action orientation inferred solely from the observed velocities."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from calibration_data import SERIES, held_archive, held_fold, source, source_fold
from fit_dynamic import setup
from fit_phase import GZIP, output_rows, save, trusted
from refinement_net import project
from ridge_field_refinement import OUT as RIDGE, choose, forecast, moments
from stage_refinement_fields import HERE as PREVIOUS, SEEDS, filestamp, trusted_bank

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
AXES = ("observed", "rotated", "coordinate")
DIMS = (1, 3, 4)
BANDS = ((0, 5), (5, 20))
ARMS = ("fixed_half", "two_band_scale", "outside_scalar") + tuple(
    f"{a}_{rule}" for a in AXES for rule in ("fitted", "energy_matched")
)


def observed_axis(x):
    v = x.diff(dim=2)
    a, b = v.unbind(dim=1)
    terms = torch.stack((a.square()-b.square(), 2*a*b, a.square()+b.square()), 1).mean(2)
    xx, xy, trace = F.avg_pool2d(terms, 3, stride=1, padding=1, count_include_pad=False).unbind(1)
    spread = torch.hypot(xx, xy)
    reliable = spread > 1e-6 * trace.clamp_min(1e-15)
    cos = torch.where(reliable, xx / spread.clamp_min(1e-24), 1)
    sin = torch.where(reliable, xy / spread.clamp_min(1e-24), 0)
    return (cos[:,None], sin[:,None]), spread / trace.clamp_min(1e-15)


def outside(d, h):
    return d - project(d, h)


def components(d, h, axis, how):
    a, b = axis
    if how == "rotated":
        a, b = -b, a
    elif how == "coordinate":
        a, b = torch.ones_like(a), torch.zeros_like(b)
    u, v = d.unbind(1)
    primal = .5 * torch.stack(((1+a)*u+b*v, b*u+(1-a)*v), 1)
    first = outside(primal, h)
    return first, d-first


def mean_lead(x, valid=None):
    if valid is None:
        return x.double().mean(DIMS)
    weight = valid[:, None]
    return (x.double()*weight).sum(DIMS)/(2*weight.sum(DIMS))


def band_table(meta, ref, residual, amp, first, second):
    q = residual - amp
    terms = dict(a=first.square(), b=second.square(), ab=first*second,
                 da=first*q, db=second*q, e=ref.square())
    vals = {k:mean_lead(v).cpu().numpy() for k, v in terms.items()}
    return pd.concat([
        meta[["file", "group", "rate", "origin"]].assign(
            band=band, **{k:v[:, i:j].mean(1) for k,v in vals.items()})
        for band, (i,j) in enumerate(BANDS)], ignore_index=True)


def solve(m):
    """Exact constrained optimum of a two-variable least-squares problem."""
    _, a, b, ab, da, db, _ = (float(m[k]) for k in ("band", "a", "b", "ab", "da", "db", "e"))
    gram = np.array([[a, ab], [ab, b]])
    rhs = np.array([da, db])
    inner = np.linalg.pinv(gram, rcond=1e-9) @ rhs
    points = [inner] if ((inner >= 0) & (inner <= 1)).all() else []
    for v in (0., 1.):
        points.extend(([v, np.clip((db-v*ab)/max(b,1e-25), 0, 1)],
                       [np.clip((da-v*ab)/max(a,1e-25), 0, 1), v]))
    return [float(v) for v in min(points, key=lambda z: z @ gram @ z - 2*(rhs @ z))]


def band_tensor(row, like):
    return like.new_tensor([row[0]]*5+[row[1]]*15).reshape(1,1,20,1,1)


def previous_factors(seed, fold):
    p = PREVIOUS/"scale_diagnostic"/str(seed)/str(fold)/"receipt.json"
    receipt = trusted(p.parent, "source_group_oof.csv")
    f = receipt["scale_coefficients"]
    return [f["early"], f["late"]], filestamp(p)


def energy(x):
    return x.square().mean(DIMS, keepdim=True)


def match_energy(x, reference):
    e = energy(x)
    desired = energy(reference)
    return torch.where(e > 1e-24, x * (desired/e.clamp_min(1e-24)).sqrt(), reference)


@torch.inference_mode()
def calibrate(seed, fold, raw):
    rows, p, y, ids = source_fold(fold, seed)
    axis, _ = observed_axis(raw["x"][ids].cuda())
    by_file = moments(p, y, rows)
    previous, ident = previous_factors(seed, fold)
    bands = band_tensor(previous, p.mean)
    records = []
    for group, members in rows.groupby("group"):
        rest = {file:q for file,q in by_file.items() if q["group"] != group}
        w, penalty, _ = choose(rest)
        ii = members.index.to_numpy()
        direction = p.difference[ii]
        raw_delta = (forecast(p, w)-p.mean)[ii]
        raw_outside = outside(raw_delta, direction)
        along = (raw_delta-raw_outside)*bands
        residual = (y-p.mean)[ii]
        local = tuple(t[ii] for t in axis)
        parts = {method:components(raw_outside, direction, local, method) for method in AXES}
        parts["scalar"] = raw_outside, torch.zeros_like(raw_outside)
        for method,(u,v) in parts.items():
            records.append(band_table(members, residual, residual, along, u, v).assign(
                axis=method, excluded_group=group, source_penalty=penalty))
    tab = pd.concat(records, ignore_index=True)
    values = ["a", "b", "ab", "da", "db", "e"]
    avg = tab.groupby(["band","axis","file"])[values].mean().groupby(level=[0,1]).mean().reset_index()
    weights = {method:[solve(row) for _,row in avg[avg.axis.eq(method)].iterrows()] for method in (*AXES, "scalar")}
    return tab, weights, previous, ident


@torch.inference_mode()
def predict(x, fixed, specialist, additive, ridge, weights, prior):
    axis, aniso = observed_axis(x.to(fixed.device))
    direction = additive-specialist
    raw = ridge-fixed
    raw_outside = outside(raw, direction)
    bands = band_tensor(prior, raw)
    along = (raw-raw_outside)*bands
    scalar = raw_outside*band_tensor([v[0] for v in weights["scalar"]], raw)
    actions = dict(fixed_half=torch.zeros_like(raw), two_band_scale=raw*bands, outside_scalar=along+scalar)
    for method in AXES:
        u,v = components(raw_outside,direction,axis,method)
        coef = weights[method]
        fitted = u*band_tensor([q[0] for q in coef], raw)+v*band_tensor([q[1] for q in coef],raw)
        matched = match_energy(fitted,scalar)
        torch.testing.assert_close(energy(matched),energy(scalar),rtol=5e-6,atol=2e-13)
        torch.testing.assert_close((matched*direction).mean(DIMS),matched.new_zeros(matched.shape[0],20),
                                   rtol=0,atol=3e-9)
        actions[f"{method}_fitted"] = along+fitted
        actions[f"{method}_energy_matched"] = along+matched
    points = {key:(fixed+d).cpu() for key,d in actions.items()}
    audit = {key:(d-along).cpu() for key,d in actions.items() if key not in ("fixed_half", "two_band_scale")}
    return points, audit, aniso.double().mean((1,2)).cpu()


def terms(meta, seed, fields, target, aniso, mask=None):
    baseline = mean_lead((target-fields["point"]["fixed_half"]).square(), mask)
    out = []
    for name, move in fields["outside"].items():
        e = target-fields["point"]["fixed_half"]
        result = dict(energy=mean_lead(move.square(),mask), alignment=mean_lead(e*move,mask), fixed_mse=baseline)
        for i in range(20):
            out.append(meta.assign(seed=seed,arm=name,lead=i+1,obs_anisotropy=aniso.numpy(),
                        **{k:v[:,i].numpy() for k,v in result.items()}))
    return pd.concat(out,ignore_index=True)


def fit_and_evaluate():
    from dataset_v5 import LOCAL

    setup()
    torch.set_num_threads(4)
    cache = held_archive()
    raw, _, _ = source()
    pio, io = trusted_bank("poitiers_inputs")
    issued, pre = trusted_bank("poitiers_predictions")
    assert pio["rows"] == issued["rows"] and not pre["read_future"] and not io["used_future"]
    fits = {}
    for seed in SEEDS:
        for fold in range(4):
            loc = OUT/str(seed)/str(fold)
            loc.mkdir(exist_ok=True,parents=True)
            tab, weight, prior, origin = calibrate(seed,fold,raw["raw"])
            tab.to_csv(loc/"crossfit_moments.csv",index=False)
            weight_id = RIDGE/str(seed)/str(fold)
            trusted(weight_id,"fit.pt")
            weight_path = weight_id/"fit.pt"
            coef = torch.load(weight_path,map_location="cpu",weights_only=True)["coefficient"].cuda()
            scope, rows, p, y, refs = held_fold(fold,seed,cache)
            y = y.cpu()
            from piv_bridge import SPLITS
            from fit_mixed_piv import base_meta
            from piv_bridge import loaded_bridge
            meta,*_ = loaded_bridge(fold)
            ids = np.flatnonzero(meta.panel.eq(scope)&meta.group.isin(SPLITS[fold]))
            assert base_meta(meta.iloc[ids]).input_sha256.tolist()==rows.input_sha256.tolist()
            x = cache[2]["x"][ids]
            point, outside_fields, anis = predict(x,p.mean,refs["motion_specialist"].cuda(),refs["native_additive"].cuda(),
                                                  forecast(p,coef),weight,prior)
            prev = pd.read_csv(PREVIOUS/"scale_diagnostic"/str(seed)/str(fold)/"physical_leads.csv.gz")
            check = prev[prev.arm.eq("two_band_scale")]
            rows_out = []
            for arm in ARMS:
                output_rows(rows_out,rows,arm,144,seed,point[arm],y,p.mean.cpu())
            raw_score = pd.DataFrame(rows_out)
            k = ["file","input_sha256","lead"]
            paired = raw_score[raw_score.arm.eq("two_band_scale")].merge(check,on=k,validate="one_to_one",suffixes=("","_previous"))
            assert len(paired)==len(rows)*20
            np.testing.assert_allclose(paired.mse,paired.mse_previous,rtol=6e-6,atol=2e-9)
            raw_score.to_csv(loc/"held_leads.csv.gz",index=False,compression=GZIP)
            keys = ["group","file","input_sha256","origin","rate"]
            terms(rows[keys],seed,dict(point=point,outside=outside_fields),y,anis).to_csv(
                loc/"held_action.csv.gz",index=False,compression=GZIP)
            save(loc,scope=scope,seed=seed,fold=fold,held_previous_parity=True,calibration=weight,
                 previous=prior,previous_scale=origin,ridge=filestamp(weight_path),code=filestamp(__file__),
                 new_native_denoises=0,new_confirmation_opened=0)
            if fold == 3:
                f = issued["fields"]
                fixed,left,right,ridge = (f[f"{seed}/{k}"] for k in ("fixed_half","motion_specialist","native_additive","matched_ridge"))
                z, a, v = predict(pio["raw"]["x"],fixed.cuda(),left.cuda(),right.cuda(),ridge.cuda(),weight,prior)
                torch.testing.assert_close(z["two_band_scale"],f[f"{seed}/two_band_scale"],rtol=7e-6,atol=2e-7)
                fits[str(seed)] = dict(point=z,outside=a,anisotropy=v)
            print(f"{seed} fold {fold}: {scope}, {len(rows)} held windows",flush=True)
    loc = OUT/"poitiers"
    loc.mkdir(exist_ok=True,parents=True)
    archive = LOCAL/"fixed_blend_residual"/"observed_action_axis_poitiers.pt"
    tmp = archive.with_suffix(".part")
    torch.save(fits,tmp)
    tmp.replace(archive)
    save(loc,known_inputs=filestamp(PREVIOUS/"source"/"poitiers_inputs.json"),
         previous_points=filestamp(PREVIOUS/"source"/"poitiers_predictions.json"),
         weights={str(s):filestamp(OUT/str(s)/"3"/"receipt.json") for s in SEEDS},
         local_name=archive.name,local_sha256=filestamp(archive),target_cache_opened=False,
         new_native_denoises=0,new_confirmation_opened=0)


def evaluate_poitiers():
    from dataset_v5 import LOCAL
    from poitiers_refinement import old_data
    from score_external import measurements

    torch.set_num_threads(4)
    loc = OUT/"poitiers"
    issued = json.loads((loc/"receipt.json").read_text())
    assert not issued["target_cache_opened"]
    pred = LOCAL/"fixed_blend_residual"/issued["local_name"]
    assert filestamp(pred)==issued["local_sha256"]
    saved = torch.load(pred,map_location="cpu",weights_only=True)
    old, truth_hash, truth = old_data(True)
    points, scores = [], []
    for seed, bank in saved.items():
        for arm, value in bank["point"].items():
            points.extend(measurements(old["rows"],arm,int(seed),value,truth["y"],truth["mask"]))
        rows = pd.DataFrame(old["rows"])
        scores.append(terms(rows[["group","file","origin"]],int(seed),bank,truth["y"],bank["anisotropy"],truth["mask"]))
    pd.DataFrame(points).to_csv(loc/"held_leads.csv.gz",index=False,compression=GZIP)
    pd.concat(scores,ignore_index=True).to_csv(loc/"held_action.csv.gz",index=False,compression=GZIP)
    dest = loc/"score"
    dest.mkdir(exist_ok=True)
    save(dest,locked_issue=filestamp(loc/"receipt.json"),truth=truth_hash,
         point_tables={f:filestamp(loc/f) for f in ("held_leads.csv.gz","held_action.csv.gz")},
         new_native_denoises=0,new_confirmation_opened=0)
    print("Scored locked native-sharing fields against 35 already-opened masked windows",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("issue","poitiers"))
    opts = parser.parse_args()
    (fit_and_evaluate if opts.phase=="issue" else evaluate_poitiers)()
