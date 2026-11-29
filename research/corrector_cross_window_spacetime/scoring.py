"""Physical whole-window, channel, trajectory and complete lead scoring."""

from collections import defaultdict
from functools import lru_cache

import numpy as np
import torch

from research.corrector_transfer_diagnosis.development import keyed_table

from .loss import boundary_differences
from .model import historical_residual
from .protocol import OUT


class Scorebook:
    def __init__(self):
        self.scores, self.leads, self.trajectories, self.regimes, self.channels = [], [], [], [], []
        self.boundary, self.track_cells = [], {}

    @torch.inference_mode()
    def add(self, scope, policy, arm, data, prediction, scale, step=6000):
        p, y, correction = (t.double() for t in (data.p, data.y, prediction))
        prior = historical_residual(data.x, data.previous_p)
        target = y-p
        error = p+correction-y
        assert torch.isfinite(error).all()
        axes = (-1, -2)
        mse = error.square().mean(axes)
        mae = error.abs().mean(axes)
        native = target.square().mean(axes)
        c = (correction*target).mean(axes)
        u = correction.square().mean(axes)
        g = 2*c-u
        floor = 1e-30
        assert float((native-mse-g).abs().max()) < 1e-15
        terms = dict(mse=mse, mae=mae, normalized_mse=mse/scale**2, native_mse=native, C=c, U=u, G=g)
        array = torch.stack(tuple(terms.values()), dim=-1).cpu().numpy()
        index = {key: i for i, key in enumerate(terms)}
        groups = defaultdict(list)
        for i, row in enumerate(data.cases):
            groups[row["file"]].append(i)
        by_track = {name: array[ids].mean(0) for name, ids in groups.items()}
        info = dict(split=scope, policy=policy, arm=arm, step=step)
        full = np.stack(list(by_track.values())).mean(0)

        def metrics(values):
            physical = {key: float(values[column]) for key, column in index.items()}
            c = physical["C"]
            u = physical["U"]
            v = physical["native_mse"]
            physical["alignment"] = c/max((u*v)**.5, floor)
            physical["amplitude_ratio"] = (u/max(v, floor))**.5
            physical["native_pct"] = 100*physical["G"]/max(v, floor)
            return physical

        overall = metrics(full.mean((0, 1)))
        self.scores.append(dict(info, **overall, windows=len(data.cases), tracks=len(groups)))
        assert abs(overall["mse"] - float(full[:, :, index["mse"]].mean())) < 1e-18
        self.leads.extend(dict(info, lead=i+1, **metrics(values)) for i, values in enumerate(full.mean(0)))
        self.channels.extend(dict(info, channel=k, **metrics(v.mean(0))) for k, v in zip(("u", "v"), full))
        self.trajectories.extend(dict(info, trajectory=name, re=data.cases[groups[name][0]]["re"],
                                      windows=len(groups[name]), **metrics(v.mean((0, 1)))) for name, v in by_track.items())
        re_group = defaultdict(list)
        for file, values in by_track.items():
            re_group[data.cases[groups[file][0]]["re"]].append(values)
        self.regimes.extend(dict(info, re=re, tracks=len(values), **metrics(np.stack(values).mean((0, 1, 2))))
                            for re, values in re_group.items())
        self.track_cells[scope, policy, arm] = {
            file: values[:, :, index["mse"]].mean(0) for file, values in by_track.items()}
        self.add_boundaries(info, groups, data, correction, target, prior)

    def add_boundaries(self, info, groups, data, guess, target, history):
        first_pred, a1_pred, a2_pred = boundary_differences(guess, history)
        first_true, a1_true, a2_true = boundary_differences(target, history)
        physical_prev = data.x[:, :, -1].double()
        p = data.p[:, :, 0].double()
        y = data.y[:, :, 0].double()
        contrasts = dict(boundary_first=(first_pred, first_true), boundary_second_1=(a1_pred, a1_true),
                         boundary_second_2=(a2_pred, a2_true), internal_first=(guess.diff(dim=2), target.diff(dim=2)),
                         internal_second=(guess.diff(n=2, dim=2), target.diff(n=2, dim=2)),
                         flow_boundary=(p+guess[:, :, 0]-physical_prev, y-physical_prev))
        for label, (pred, ref) in contrasts.items():
            for name, a, b in (("all", pred, ref), ("u", pred[:, :1], ref[:, :1]), ("v", pred[:, 1:], ref[:, 1:])):
                arrays = torch.stack([field.flatten(1).mean(1) for field in ((a-b).square(), a.square(), b.square(), a*b)], dim=1)
                observed = arrays.cpu().numpy()
                for cohort, selections in (("all", groups), ("trajectory", {k: {k: v} for k, v in groups.items()})):
                    batches = {"all": selections} if cohort=="all" else selections
                    for identity, selected in batches.items():
                        match, pe, te, dot = np.stack([observed[idx].mean(0) for idx in selected.values()]).mean(0).tolist()
                        self.boundary.append(dict(info, structure=label, channel=name, cohort=cohort, identity=identity,
                                                  matching_mse=match, prediction_energy=pe, target_energy=te,
                                                  cosine=dot/max((pe*te)**.5, 1e-30)))

    def write(self):
        for name in ("scores", "leads", "trajectories", "regimes", "channels"):
            keyed_table(OUT / f"{name}.csv", getattr(self, name))
        keyed_table(OUT / "boundary_matching.csv", self.boundary)
        keyed_table(OUT / "holdout_results.csv", [r for r in self.scores if r["split"].startswith("holdout_")])


@lru_cache(None)
def draws(size):
    return np.random.default_rng(42).integers(size, size=(10000, size))


def interval(delta):
    low, high = np.percentile(delta[draws(len(delta))].mean(1), (2.5, 97.5))
    return dict(gain=float(delta.mean()), lower=float(low), upper=float(high),
                improved=int((delta > 0).sum()), tracks=len(delta))


def paired(candidate, control):
    gain = interval(control-candidate)
    boot = draws(len(candidate))
    low, high = np.percentile(100*(1-candidate[boot].mean(1)/control[boot].mean(1)), (2.5, 97.5))
    return dict(gain, pct=float(100*(1-candidate.mean()/control.mean())), lower_pct=float(low), upper_pct=float(high))
