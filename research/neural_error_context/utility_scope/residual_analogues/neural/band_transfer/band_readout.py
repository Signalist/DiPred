"""Matched linear screens for the signed, band-resolved SimpleRes residual."""

import torch

from band_basis import BANDS, bands, demean, norm, tile, unit, untile
from projected_phase import CUTS

BASE = "simple_refit"
ARMS = ("native_signed", "history_signed", "matched_motion", "mispaired_time", "misplaced_value")
RIDGE = .03
DIMENSIONS = 8
SEGMENTS = 4


def increments(prediction, last):
    return prediction-torch.cat((last, prediction[:, :, :-1]), dim=2)


def supply(bank):
    # The future target is not extracted or passed into the issued feature bank.
    x, point, support = (bank[k] for k in ("x", BASE, "support"))
    last = x[:, :, -1:]
    history = bank["strong_state_history"]
    native, historical = bank["native"], bank["empirical"]
    ordinary = bank["ordinary_logit"]
    observed = [x[:, :, cut:cut+4] for cut in CUTS]
    anchor = [x[:, :, cut-1:cut] for cut in CUTS]
    forecasts = [y-e for y,e in zip(observed,support.split(4,dim=2))]
    aux_key = torch.cat([increments(v,p) for v,p in zip(forecasts,anchor)], dim=2)
    movement = torch.cat([increments(v,p) for v,p in zip(observed,anchor)], dim=2)
    common = [point-last, history-point, increments(point,last), ordinary-point]
    query = dict(native=[native-point,increments(native,last)], history=[historical-point,increments(historical,last)])
    return [bands(x) for x in common], {k:[bands(v) for v in v] for k,v in query.items()}, [bands(v) for v in (aux_key,support,movement)]


def support_by_cut(v):
    by_cut = v.unflatten(1, (len(CUTS), 4))
    return (by_cut-by_cut.mean(2, keepdim=True)).flatten(1, 2)


def design(supplied, band, arm):
    base, queries, source = supplied
    name = "history" if arm == "history_signed" else "native"
    core = [tile(v[band]) for v in (*base, *queries[name])]
    key, value, observation = (tile(v[band]) for v in source)
    if arm == "matched_motion":
        value = unit(observation)*norm(value)
    if arm == "mispaired_time":
        other = value.unflatten(1, (len(CUTS), 4)).roll(2, dims=2).flatten(1, 2)
        value = unit(other)*norm(value)
    if arm == "misplaced_value":
        value = unit(value.roll((1,1), dims=(2,3)))*norm(value)
    query = core[-1]
    route = (2.5 * torch.einsum("ntijv,nkijv->ntijk", unit(query), unit(key))).softmax(-1)
    context = [torch.einsum("ntijk,nkijv->ntijv", route, v) for v in (value, support_by_cut(value))]
    return torch.stack([*core,*context], dim=-1)


def parts(phi):
    mean = phi.mean(1)
    n,t = phi.shape[:2]
    label = torch.arange(t,device=phi.device)//5
    block = (label[:,None] == torch.arange(SEGMENTS,device=phi.device)[None,:]).to(phi.dtype)
    dynamic = phi.unsqueeze(-2)*block.reshape(1,t,1,1,1,SEGMENTS,1)
    return mean, demean(dynamic).flatten(-2)


def sufficient(phi, target):
    center, variation = parts(phi)
    target = target.double()
    out = []
    for f, y in ((center,target.mean(1)),(variation,demean(target))):
        weight = target.shape[1] if f.ndim==center.ndim else 1
        x = f.flatten(0,-2).double()
        z = y.reshape(-1)
        out.extend(((x.T @ x)*weight,(x.T @ z)*weight))
    return out


def coefficients(stats):
    w = []
    for gram,rhs in zip(stats[::2],stats[1::2]):
        lhs=gram+RIDGE*gram.diag().clamp_min(1e-14).diag()
        solution=torch.linalg.solve(lhs,rhs)
        assert solution.isfinite().all()
        w.append(solution.float())
    return w


def apply(phi, w, target_band):
    base,dynamic = parts(phi)
    update = (base @ w[0]).unsqueeze(1) + dynamic @ w[1]
    return untile(update, target_band)
