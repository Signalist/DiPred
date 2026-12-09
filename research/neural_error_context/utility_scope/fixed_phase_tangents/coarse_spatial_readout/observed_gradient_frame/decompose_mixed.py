"""Score orthogonal correction bands from previously frozen forecasts."""

import pandas as pd
import torch
from torch.nn import functional as F

from boundary_data import load_fold
from fit_phase import GZIP, save, trusted
from run_gradient_probe import CACHE, HERE, OUT, PREVIOUS, TRANSFER, archive, point_scores
from score_innovation_assay import files
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp


def parts(delta):
    mean = F.avg_pool3d(delta, (1, 8, 8)).repeat_interleave(8, -1).repeat_interleave(8, -2)
    return mean, delta - mean


def run():
    torch.set_num_threads(4)
    trust = trusted(OUT, "physical_leads.csv.gz")
    previous = PREVIOUS / "numerical_refit"
    note = trusted(TRANSFER, "registration.csv")
    p = torch.load(archive(note, "packet_file", "packet_sha256"), map_location="cpu", weights_only=True)
    y = torch.load(archive(note, "targets_file", "targets_sha256"), map_location="cpu", weights_only=True)
    raw = pd.read_csv(OUT / "physical_leads.csv.gz", low_memory=False)
    results = []
    for j in (0, 1, 2):
        note = trusted(previous / str(j), "mixed_order.csv")
        f = CACHE / note["forecast_cache"]
        assert filestamp(f) == note["forecast_issue"]
        issued = torch.load(f, map_location="cpu", weights_only=True)
        measured, _ = load_fold(j)
        obs, truth, _ = measured["held"]
        for scope, variants in issued.items():
            if scope == "measured_original":
                fields, label, anchor = obs, truth, obs["hidden"]
            else:
                key = f"{j}/{scope}"
                fields, label, anchor = p[key], y[key], p[key]["direct"]
            fore = variants[384]["mixed_detail"]
            c, d = parts(fore-anchor)
            energy_cross = (c*d).mean((1, 3, 4))
            torch.testing.assert_close(energy_cross, torch.zeros_like(energy_cross), atol=6e-10, rtol=0)
            out = point_scores(fields, label, anchor, {"mixed_detail": fore, "mixed_coarse_part": anchor+c,
                                                       "mixed_detail_part": anchor+d}, scope, j)
            v = out.pivot(index=["file", "rate", "boundary", "lead"], columns="arm", values="utility")
            assert (v.mixed_detail - v.mixed_coarse_part - v.mixed_detail_part).abs().max() < 2e-8
            results.append(out)
    data = pd.concat(results, ignore_index=True)
    keys = ["scope", "fold", "group", "file", "rate", "boundary", "lead", "arm"]
    reproduced = data.query('arm=="mixed_detail"').merge(raw.query('arm=="mixed_detail"'), on=keys,
                                                         validate="one_to_one")
    assert len(reproduced) == len(data)//3
    torch.testing.assert_close(torch.from_numpy(reproduced.mse_x.to_numpy()).double(),
                               torch.from_numpy(reproduced.mse_y.to_numpy()), atol=1e-9, rtol=5e-6)
    both = pd.concat([data,raw.query('arm in ["reference","cartesian_signed","gradient_unsigned"]')],
                     ignore_index=True)
    both = both.assign(first=both.mse.where(both.lead.eq(1)), early5=both.mse.where(both.lead.le(5)),
                       late5=both.mse.where(both.lead.ge(16)))
    out = []
    absolute = []
    for scope, tab in both.groupby("scope"):
        keyed = files(tab, ["arm"], ("mse","first","early5","late5","dynamic","lag1","lag4","base",
                                    "energy","alignment","utility"))
        absolute.append(keyed.groupby("arm").mean().reset_index().assign(scope=scope))
        for metric in ("mse","first","early5","late5","dynamic","lag1","lag4"):
            r = keyed[metric].unstack("arm")
            for k in r.columns:
                if k != "reference":
                    out.append(dict(scope=scope, metric=metric, arm=k, reference="reference", **boot(r[[k,"reference"]],gain)))
    destination = HERE / "decomposition"
    destination.mkdir(exist_ok=True)
    both.to_csv(destination / "physical_leads.csv.gz", index=False, compression=GZIP)
    pd.DataFrame(out).to_csv(destination / "paired.csv", index=False)
    pd.concat(absolute, ignore_index=True).to_csv(destination / "absolute.csv", index=False)
    save(destination, code=filestamp(__file__), source=trust["products"]["physical_leads.csv.gz"],
         historical_mixed_rows=len(reproduced), new_native_denoises=0, new_confirmation_opened=0)
    print(pd.DataFrame(out).query('metric=="mse"').pivot(index="scope",columns="arm",values="effect_pct").to_string())


if __name__ == "__main__":
    run()
