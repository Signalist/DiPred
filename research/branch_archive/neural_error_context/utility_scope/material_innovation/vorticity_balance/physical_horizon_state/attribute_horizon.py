"""Decompose held-out errors relative to the joint source fit in physical velocities."""

import pandas as pd
import torch

from acquire_poitiers import sha_file
from fit_horizon_state import OUT, ROOT, fixed_forecast, open_cache, pack, predict, restore, save_receipt
from fit_measured_scope import SEEDS
from frame_reference import predict as linear_predict
from initial_inputs import KEYS, fields, fold, sources
from matched_reference import OUT as REF, fixed_pairs
from run_innovations import read_json

PARTS = ("total", "mean", "dynamic")


def terms(before, delta):
    values = (before.square(), 2 * (before * delta), delta.square())
    return torch.stack([v.mean(dim=(1, 2, 3, 4)) for v in values], dim=1)


def bands(rate, typ):
    j = torch.arange(1, 21, device=rate.device)
    tau = j * rate * .02
    if typ == "all":
        return j.ge(1)
    if typ == "short":
        return tau.le(.120001) & j.gt(1)
    if typ == "middle":
        return tau.gt(.120001) & tau.le(.240001)
    if typ == "late":
        return tau.gt(.240001)
    raise ValueError(typ)


def decomposition(before, change):
    mean_base, mean_delta = (v.mean(dim=2, keepdim=True) for v in (before, change))
    total = terms(before, change)
    mean = terms(mean_base, mean_delta)
    dynamic = terms(before - mean_base, change - mean_delta)
    assert (total - mean - dynamic).abs().amax().item() < 1e-8
    direct = (before - change).square().mean(dim=(1, 2, 3, 4))
    assert (direct - (total[:, 0] - total[:, 1] + total[:, 2])).abs().amax().item() < 1e-8
    return dict(total=total, mean=mean, dynamic=dynamic)


@torch.inference_mode()
def run():
    panels, held, middle, archive = sources()
    bank = fields((*panels.values(), middle))
    nested = open_cache()
    assert sha_file(REF / "weights.json") == read_json(REF / "receipt.json")["products"]["weights.json"]
    weights = {(r["fold"], r["arm"]): r["coeff"] for r in read_json(REF / "weights.json")}
    rows = []
    for i, groups in enumerate(held):
        _, _, _, _, legal, _, scope = fold(panels, groups, middle, i)
        prior = nested["folds"][i]
        assert prior["outer_rows"] == legal["rows"][KEYS].to_dict("records")
        direct, first = (prior[k].cuda() for k in ("primary_outer", "seed_outer"))
        cues = pack(legal, bank, direct, first)
        rate = cues[-1].long()
        axis = fixed_pairs(cues[0], first)
        centre = fixed_forecast(direct, first)
        joint = direct + linear_predict(axis, direct.new_tensor(weights[i, "joint_by_rate_lead"]), rate)
        joint[:, :, 0] = centre[:, :, 0]
        truth = legal["y"].cuda()
        for seed in SEEDS:
            for arm in ("physical_seed", "index_seed"):
                directory = OUT / str(seed)
                path = directory / str(i) / arm
                assert sha_file(path / "receipt.json") == read_json(directory / "receipt.json")["fits"][f"{i}/{arm}"]
                pred = centre + predict(restore(path, 480), cues, arm).cuda()
                assert torch.equal(pred[:, :, 0], joint[:, :, 0])
                for label, ref in (("joint_by_rate_lead", joint), ("seed_only", centre)):
                    e, delta = truth - ref, pred - ref
                    for cadence in (1, 2):
                        ix = rate.eq(cadence)
                        same_clock = legal["rows"].loc[ix.cpu().numpy(), KEYS].to_dict("records")
                        for typ in ("all", "short", "middle", "late"):
                            j = bands(rate.new_tensor(cadence), typ)
                            for part, block in decomposition(e[ix][:, :, j], delta[ix][:, :, j]).items():
                                rows.extend(dict(scope=scope, fold=i, seed=seed, arm=arm, reference=label,
                                                 time_band=typ, component=part, **row,
                                                 reference_mse=base, dot=dot, energy=energy, utility=dot-energy)
                                            for row, (base, dot, energy) in zip(same_clock, block.tolist()))
    out = ROOT / "attribution"
    out.mkdir(exist_ok=True)
    q = pd.DataFrame(rows)
    q.to_csv(out / "raw.csv", index=False)
    group = ["scope", "rate", "time_band", "arm", "reference", "component"]
    values = ["reference_mse", "dot", "energy", "utility"]
    summary = q.groupby([*group, "file"])[values].mean().groupby(level=group).mean().reset_index()
    summary["utility_pct"] = 100 * summary.utility / summary.reference_mse
    summary.to_csv(out / "summary.csv", index=False)
    save_receipt(out, "receipt.json", code=sha_file(__file__), archive=archive, new_native_denoises=0,
                 reference=sha_file(REF / "receipt.json"), new_confirmation_opened=0,
                 fits={str(seed): sha_file(OUT / str(seed) / "receipt.json") for seed in SEEDS})
    print(summary.query("arm=='physical_seed' and reference=='joint_by_rate_lead' and component=='total'")[
        ["scope", "rate", "time_band", "dot", "energy", "utility_pct"]].round(8).to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
