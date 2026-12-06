"""Test overlapping legal observed-support errors before training another neural candidate."""

import json
from pathlib import Path

import pandas as pd
import torch

from analyze_alignment import paired, render
from episode_data import Support
from fit_material import set_device
from kinematics_data import digest
from measured_overlap import IDENT
from phase_directions import adjacent, dot, field, oracle_shift, shift, vectors
from phase_readout import cosine, local_rms
from physical_metrics import rows
from revision_data import load_roles
from revision_refs import compare_simple

HERE = Path(__file__).resolve().parent
OUT = HERE / "records"
BASE = "simple_refit"
CUTS = ((6, 8), (10, 12), (14, 16))
ROLES = ("fit", "source_selection")
FEATURES = ("aligned_pair", "other_target", "other_location", "single_origin", "matched_motion")


def short_window(x, c, helper):
    prefix = x[:, :, :c].contiguous()
    point = torch.cat([helper.ff(p)[:, :, :4] for p in prefix.split(24)], dim=0)
    obs = x[:, :, c:c+4]
    odd, even = adjacent(prefix[:, :, -1:], point)
    residual = vectors(obs - point)
    return obs, residual, odd, even


def read_observed(x, index, helper):
    table, previous, current, early_last, flow = [], [], [], [], []
    for a, b in CUTS:
        obs_a, e_a, odd_a, even_a = short_window(x, a, helper)
        obs_b, e_b, odd_b, even_b = short_window(x, b, helper)
        d = b - a
        assert torch.equal(obs_a[:, :, d:], obs_b[:, :, :-d])
        e, odd, even = (v[:, :, :, :-d] for v in (e_b, odd_b, even_b))
        q_a = oracle_shift(e_a, odd_a, even_a)[:, :, :, d:]
        q_b = oracle_shift(e, odd, even)
        earlier = shift(odd, even, q_a)
        control = dict(fixed=torch.zeros_like(e), later_oracle=shift(odd, even, q_b), observed_pair=earlier,
                       other_location=shift(odd, even, q_a.roll(1, dims=2)),
                       wrong_target=shift(odd, even, q_a.flip(3)), sign_flipped=shift(odd, even, -q_a))
        prefix = index[list(IDENT)].copy().assign(first_prefix=a, second_prefix=b)
        motion = vectors(x[:, :, b:b+4] - x[:, :, b-1:b+3])[:, :, :, :-d]
        phase_motion = cosine(odd, motion)
        for k, inc in control.items():
            mse = (e - inc).square().flatten(1).mean(1)
            alignment = cosine(q_a.flatten(1), q_b.flatten(1)).squeeze(-1)
            table.append(prefix.assign(arm=k, mse=mse.cpu().numpy(), shift_cosine=alignment.cpu().numpy()))
        previous.append(q_a.mean(3))
        current.append(q_b.mean(3))
        early_last.append(q_a[:, :, :, -1])
        flow.append(phase_motion.mean(3))
    return pd.concat(table, ignore_index=True), *(torch.cat(f, dim=-1) for f in (previous, current, early_last, flow))


def features(data, previous, current, early_last, flow, odd):
    x, p, b = (data[k] for k in ("x", BASE, "native"))
    motion = vectors(x[:, :, -1:] - x[:, :, -5:-4]) / 4
    split = odd.unflatten(3, (4, 5)).flatten(4)
    forecast_motion = odd.unflatten(3, (4, 5)).mean(4)
    disagreement = vectors(b - p).unflatten(3, (4, 5)).flatten(4)
    scale = local_rms(motion).clamp_min(5e-5)
    time = torch.linspace(.25, 1., 4, device=x.device).view(1, 1, 1, 4, 1).expand(len(x), 4, 4, -1, -1)
    common = torch.cat((torch.ones_like(time), time, (local_rms(split) / scale).log1p(),
                        (local_rms(disagreement) / scale).log1p(), cosine(split, disagreement),
                        cosine(forecast_motion, motion)), dim=-1)
    strength = torch.cat((current.abs(), previous.abs(), flow.abs()), dim=-1).unsqueeze(3).expand(-1, -1, -1, 4, -1)
    source = dict(aligned_pair=current, other_target=current.roll(1, dims=-1),
                  other_location=current.roll(1, dims=2), single_origin=early_last, matched_motion=flow.sign()*current.abs())
    plans = {}
    for name, latest in source.items():
        signed_change = (latest-previous).unsqueeze(3).expand(-1, -1, -1, 4, -1)
        signed_prior = previous.unsqueeze(3).expand_as(signed_change)
        observation = flow.unsqueeze(3).expand_as(signed_change)
        plans[name] = torch.cat((common, strength, signed_prior, observation, signed_change), dim=-1)
    return plans


def fit_linear(phi, odd, residual, train):
    d = odd[train].double().unflatten(3, (4, 5)).flatten(4)
    e = residual[train].double().unflatten(3, (4, 5)).flatten(4)
    f = phi[train].double().reshape(-1, phi.size(-1))
    power = dot(d, d).reshape(-1, 1)
    z = dot(d, e).reshape(-1, 1)
    lhs = f.T @ (f * power)
    penalty = .01 * lhs.diagonal().mean()
    rhs = f.T @ z
    weights = torch.linalg.solve(lhs + penalty * torch.eye(len(lhs), device=lhs.device), rhs)
    return weights.to(phi.dtype)


@torch.inference_mode()
def main():
    set_device()
    OUT.mkdir(exist_ok=True)
    data, index, archive = load_roles(ROLES, ["x", "y", "native", BASE])
    compare_simple(data)
    assert index.groupby("role").file.nunique().to_dict() == {"fit":31,"source_selection":15}
    train = index.role.eq("fit").to_numpy()
    assert set(index.loc[train, "file"]).isdisjoint(index.loc[~train, "file"])
    helper = Support()
    short, early, late, last_early, motion = read_observed(data["x"], index, helper)
    short.to_csv(OUT / "observed_pairs.csv", index=False)
    observed = []
    for (role, a, b), g in short.groupby(["role", "first_prefix", "second_prefix"]):
        for arm in g.arm.unique():
            if arm != "fixed":
                stat = paired(g[g.arm.isin((arm, "fixed"))], "mse", "arm", arm, "fixed")
                observed.append(dict(role=role, first_prefix=a, second_prefix=b, arm=arm, **stat))
    pd.DataFrame(observed).to_csv(OUT / "observed_paired.csv", index=False)
    odd, _ = adjacent(data["x"][:, :, -1:], data[BASE])
    design = features(data, early, late, last_early, motion, odd)
    target = vectors(data["y"] - data[BASE])
    assessed = {BASE: data[BASE], "native":data["native"]}
    trained = {}
    for arm, phi in design.items():
        beta = fit_linear(phi, odd, target, train)
        q = (phi @ beta).clamp(-1, 1).repeat_interleave(5, dim=3)
        assessed[arm] = data[BASE] + field(q * odd)
        trained[arm] = beta.flatten().cpu().tolist()
    forecasts = []
    for arm, prediction in assessed.items():
        forecasts.extend(rows(index[list(IDENT)].to_dict("records"), arm, prediction, data["y"], data[BASE]))
    complete = pd.DataFrame(forecasts)
    assert len(complete) == 19320 and not complete.duplicated([*IDENT, "arm", "lead"]).any()
    assert complete.groupby([*IDENT, "arm"]).lead.size().eq(20).all()
    complete.to_csv(OUT / "future_leads.csv.gz", index=False)
    complete = complete.assign(first=complete.mse.where(complete.lead.eq(1)),
                               early5=complete.mse.where(complete.lead.le(5)),
                               late5=complete.mse.where(complete.lead.ge(16)))
    comparisons = []
    for role, g in complete.groupby("role"):
        for ref in sorted(assessed.keys() - {"aligned_pair"}):
            pair = g[g.arm.isin(("aligned_pair", ref))]
            for metric in ("mse", "first", "early5", "late5", "dynamic", "lag1", "lag4"):
                stat = paired(pair, metric, "arm", "aligned_pair", ref)
                comparisons.append(dict(role=role, reference=ref, metric=metric, **stat))
    pd.DataFrame(comparisons).to_csv(OUT / "future_paired.csv", index=False)
    normalized = complete.groupby(["role", "file", "arm", "lead"]).mse.mean()
    curve = normalized.groupby(level=["role", "arm", "lead"]).mean().reset_index()
    curve.to_csv(OUT / "future_curves.csv", index=False)
    labels = dict(native="Native DiPred", simple_refit="Frozen SimpleRes", aligned_pair="Paired support",
                  other_target="Wrong target", other_location="Wrong location", single_origin="Early origin only",
                  matched_motion="Matched observed motion")
    for role, g in curve.groupby("role"):
        m = g.pivot(index="lead", columns="arm", values="mse")
        assert m.index.tolist() == list(range(1, 21))
        render(m, labels, OUT / role)
    receipt = dict(code=digest(Path(__file__)), encoder_source=digest(Path(type(helper.ff).__call__.__code__.co_filename)),
                   auxiliary_tree=digest(helper.ff.tree_path), archive=archive, short_pairs=len(short),
                   held_files=15, train_files=31, evaluated_leads=len(complete), weights=trained, ridge=.01,
                   native_calls=0, independent_confirmation_opened=0)
    (OUT / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("Verified overlapping observed support and", len(complete), "prospective physical leads", flush=True)


if __name__ == "__main__":
    main()
