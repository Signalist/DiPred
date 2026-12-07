"""Compare neural common-risk calibration with simple observed-activity regression."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from data_band import MatchedWindows
from expert_risk import context, observation_terms
from fit_episode import strategy
from fit_horizon_state import save_receipt
from fit_joint_risk import ROOT, DUAL_RUN, HISTORY_FITS, NATIVE_FITS, by_rate, forecasts, geometry_source
from fit_pair_state import load
from hidden_cache import HiddenArchive, RECORD, tensor_keys
from ridge_data import FOLDS
from score_components import checked
from score_external import GZIP
from train_prefix import configure

OUT = ROOT / "magnitude_controls"


def cues(data, disagreement):
    activity = data.features[:, 6:8].sinh().square().mean(1).sqrt()
    last = data.features[:, 2:4].sinh().square().mean(1).sqrt()
    inputs = (torch.ones_like(activity), (activity * 10).log1p(), (last * 10).log1p())
    if disagreement:
        inputs += ((data.energy[:, 0].sqrt() * 10).log1p(),)
    return torch.stack(inputs, dim=-1).double()


def regress(data, truth, weights, disagreement):
    x = cues(data, disagreement)
    z = (truth / data.prior)[:, 0].double()
    param = torch.zeros(x.shape[-1], device=x.device, dtype=x.dtype, requires_grad=True)
    optimizer = torch.optim.LBFGS([param], lr=.8, max_iter=50, line_search_fn="strong_wolfe")
    trace = []

    def loss():
        optimizer.zero_grad(set_to_none=True)
        log = (x @ param).clamp(-4, 4)
        mean_score = ((z * (-log).exp() + log) * weights).mean() + .002 * param[1:].square().sum()
        mean_score.backward()
        trace.append(mean_score.item())
        return mean_score

    optimizer.step(loss)
    assert np.isfinite(trace).all()
    return param.detach(), trace


def run():
    bank, archive = MatchedWindows(), HiddenArchive()
    OUT.mkdir(exist_ok=True, parents=True)
    old = ROOT / "fits/42_960"
    registry = dict(code=sha_file(__file__), dependent=sha_file(old / "receipt.json"),
                    anchor=sha_file(DUAL_RUN / "receipt.json"), source=bank.provenance,
                    native=sha_file(RECORD / "receipt.json"))
    write(OUT / "definition.json", registry)
    result, optimize, params = [], [], []
    armset = {"past_activity": False, "activity_disagreement": True}
    for fold in range(len(FOLDS)):
        p, _, targets, matches, _, cut, *_ = bank.fold(fold)
        base, proxy = strategy("measured", fold, 42, cut)
        mods = [load(path / str(fold) / "pair_mse", 960) for path in (NATIVE_FITS, HISTORY_FITS)]
        source, y, w, prior, _, ids = geometry_source(fold, mods, archive, base, proxy, p, matches)
        meta = p.data["rows"].iloc[ids]
        weight = y.new_tensor(1 / meta.file.map(meta.file.value_counts()).to_numpy())
        weight = (weight / weight.mean())[:, None, None, None]
        source_risk = observation_terms(y, source)[0]
        fits = {}
        for method, d in armset.items():
            coef, trace = regress(source, source_risk, weight, d)
            optimize.extend(dict(fold=fold, method=method, eval=i, objective=f) for i, f in enumerate(trace, 1))
            params.extend(dict(fold=fold, method=method, coefficient=i, value=f)
                          for i, f in enumerate(coef.tolist()))
            fits[method] = coef
        seen = set(tensor_keys(p.data["x"][ids]))
        for case in targets:
            assert seen.isdisjoint(tensor_keys(case.data["x"]))
            z, m, diff = forecasts(case, slice(None), archive, base, proxy, mods)
            meta = case.data["rows"].reset_index(drop=True)
            d = context(z, m, diff, by_rate(meta, w).clamp(0, 1), by_rate(meta, prior))
            y0 = observation_terms(case.data["y"], d)[0][:, 0]
            for method, use in armset.items():
                forecast = d.prior[:, 0] * (cues(d, use) @ fits[method]).clamp(-4, 4).exp()
                e = (forecast - y0).square().mean((2, 3))
                s = (d.prior[:, 0] - y0).square().mean((2, 3))
                keys = meta[["file", "group", "rate", "boundary"]]
                repeat = keys.loc[keys.index.repeat(20)].reset_index(drop=True)
                result.append(repeat.assign(arm=method, scope=case.scope, lead=np.tile(np.arange(1, 21), len(d)),
                                            squared_moment_error=e.flatten().cpu().numpy(),
                                            static_moment_error=s.flatten().cpu().numpy()))
        print(f"Fold {fold}: past-activity calibration complete.", flush=True)
    q = pd.concat(result, ignore_index=True)
    q.to_csv(OUT / "moment_leads.csv.gz", index=False, compression=GZIP)
    pd.DataFrame(params).to_csv(OUT / "coefficients.csv", index=False)
    pd.DataFrame(optimize).to_csv(OUT / "training.csv", index=False)
    cols = ["scope", "file", "group", "rate", "boundary", "lead", "arm", "squared_moment_error", "static_moment_error"]
    prior = checked(old, "moment_leads.csv.gz")
    x = pd.concat((q[cols], prior[prior.arm.isin(("joint_signed", "joint_empty"))][cols]), ignore_index=True)
    levels = ["scope", "rate", "arm"]
    table = x.groupby(levels+["file"])[cols[-2:]].mean().groupby(level=levels).mean()
    table["skill_pct"] = 100 * (1-table.squared_moment_error/table.static_moment_error)
    table.to_csv(OUT / "skill.csv")
    save_receipt(OUT, "receipt.json", definition=sha_file(OUT / "definition.json"), optimizer_evaluations=len(optimize),
                 updates=0, new_native_denoises=0, new_confirmation_opened=0)
    print(table.loc["measured_original"].round(6).to_string(), flush=True)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
