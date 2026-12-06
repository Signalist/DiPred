"""Point-risk and fixed-weight adaptation diagnostics on registered trajectories."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from episode_data import HERE, STATE, CAD, VALID, PACKETS, device, load_episode, prepare, subsets, file_hash, ANCHOR
from direction_data import REFS, physical
from fit_cadence import IDS, REGIMES
from score_differential import trace
from local_response import ARMS, DIRECTED, DirectionAdapter, adapt_inputs, uniform_estimate

METRICS = ("mse", "dynamic", "mean_field", "lag1", "lag4", "fluctuation", "fluct_corr", "energy", "dot")


def checkpoints(root, seeds, steps, arms):
    result, hashes = {}, {}
    for arm in arms:
        for seed in seeds:
            path = root / f"{arm}_{seed}_{steps}.pt"
            receipt = root / f"{arm}_{seed}_{steps}_identity.json"
            data = json.loads(receipt.read_text())
            hashes[path.name] = file_hash(path)
            assert data["checkpoint_sha"] == hashes[path.name] and data["center"] == file_hash(ANCHOR)
            saved = torch.load(path, map_location="cpu")
            assert (saved["training_role"], saved["seed"], saved["budget"]) == (arm, seed, steps)
            model = DirectionAdapter(saved["width"], arm).cuda().eval().requires_grad_(False)
            model.load_state_dict(saved["weight"])
            result[arm, seed] = model
    return result, hashes


def summaries(data, output):
    g = REGIMES + ["seed", "arm", "file"]
    tab = data.groupby(g)[list(METRICS)].mean()
    check = (data.rate.eq(1) & data.lead.mod(2).eq(0)) | (data.rate.eq(2) & data.lead.le(10))
    check = data["role"].eq("sim_validation") & check
    tab["common"] = data[check].groupby(g).mse.mean()
    for n, mask in (("first", data.lead == 1), ("early5", data.lead <= 5), ("late5", data.lead >= 16)):
        tab[n] = data[mask].groupby(g).mse.mean()
    tab.to_csv(output / "files.csv.gz")
    tab.groupby(level=g[:-1]).mean().to_csv(output / "domains.csv")
    c = data.groupby(g + ["lead"]).mse.mean().groupby(level=g[:-1] + ["lead"]).mean()
    assert (c.groupby(level=g[:-1]).size() == 20).all()
    c.to_csv(output / "curves.csv")


def append_prior(raw, seeds):
    baseline = STATE / "strong_replicate" / "physical_leads.csv.gz"
    files = pd.read_csv(baseline, low_memory=False)
    files = files[(files.seed == 42) & files.arm.isin(["state_carry", "history_carry"])]
    keys = IDS + ["lead"]
    out = []
    for s in seeds:
        mark = raw.loc[raw.seed.eq(s) & raw.arm.eq("strong_H"), keys]
        hold = files.loc[files.arm.eq("state_carry"), keys]
        assert len(hold.merge(mark, on=keys, validate="one_to_one")) == len(mark) == len(hold)
        renamed = files.arm.map({"state_carry": "strong_state", "history_carry": "strong_state_history"})
        out.append(files.assign(seed=s, arm=renamed))
    return pd.concat([raw, *out], ignore_index=True), file_hash(baseline)


@torch.inference_mode()
def run(root, seeds, steps, arms, roles=VALID, interventions=True, verify_selected=True):
    device()
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    models, identity = checkpoints(root, seeds, steps, arms)
    result, state_rows = [], []
    for role in roles:
        pool = load_episode(role)
        issued = prepare(role)
        inds = subsets(issued, role)
        assert [issued["meta"][i] for i in inds] == pool["meta"]
        for i in range(0, len(inds), 16):
            sl = slice(i, i + 16)
            keys = pool["meta"][sl]
            fields = {k: pool[k][sl].cuda() for k in ("h", "y", "mag", "odd", "u", "unit") + PACKETS}
            b, y = physical(fields["h"]), physical(fields["y"])
            assert torch.equal(y, issued["y"][inds[sl]].cuda())
            refs = issued["refs"][inds[sl]].cuda()
            zero = torch.zeros_like(b)
            unit = fields["unit"][..., None]
            for seed in seeds:
                header = [dict(k, seed=seed) for k in keys]
                delta = physical(uniform_estimate(fields["gram"], fields["cross"], fields["u"][:, 0].float()) * unit)
                result.extend(trace(header, "uniform_local", b + delta, y, b, zero, delta))
                result.extend(trace(header, "strong_H", b, y, b, zero, zero))
                for j, arm in enumerate(REFS):
                    pred = refs[:, j]
                    finite = pred.isfinite().flatten(1).all(1)
                    if finite.any():
                        result.extend(trace([a for a, use in zip(header, finite) if bool(use)], arm,
                                            pred[finite], y[finite], b[finite], zero[finite], zero[finite]))
                for arm in arms:
                    net = models[arm, seed]
                    args = adapt_inputs(fields, slice(None), arm)
                    prediction, response, turning = net(*args, return_state=True)
                    d = physical(prediction)
                    result.extend(trace(header, arm, b + d, y, b, zero, d))
                    state = torch.stack((response.diagonal(dim1=-2, dim2=-1).square().sum(-1),
                                         response[..., 0, 1].square() + response[..., 1, 0].square(),
                                         turning.square().mean(-1), prediction.square().mean(-1)),
                                        dim=-1).mean((1, 2, 3)).tolist()
                    state_rows.extend(dict(r, arm=arm, **dict(zip(("diagonal", "off_diagonal", "mapped_energy",
                                                                 "prediction_energy"), v))) for r, v in zip(header, state))
                    if arm == "adapt_matrix" and interventions:
                        for k, name in (("zero_signed", "drop_response"), ("uniform", "uniform_weights")):
                            alt = physical(net(*args, state_mode=k))
                            result.extend(trace(header, name, b + alt, y, b, zero, alt))
        print(role, len(inds), flush=True)
    raw = pd.DataFrame(result)
    if verify_selected:
        for a in arms:
            for s in seeds:
                measured = raw[(raw.arm == a) & (raw.seed == s)].groupby(IDS).mse.mean()
                previous = pd.read_csv(root / f"{a}_{s}_{steps}_windows.csv.gz").set_index(IDS).mse
                compared = pd.concat([measured.rename("current"), previous.rename("validation")], axis=1)
                align = np.allclose(compared.current, compared.validation, atol=2e-8, rtol=2e-5)
                if not align:
                    print(a, s, (compared.current - compared.validation).abs().describe(), flush=True)
                assert len(compared) == len(previous) == len(measured) and align
    whole, ancestor = append_prior(raw, seeds)
    assert not whole.duplicated(IDS + ["seed", "arm", "lead"]).any()
    whole.to_csv(root / "physical_leads.csv.gz", index=False)
    pd.DataFrame(state_rows).to_csv(root / "adaptation_state.csv.gz", index=False)
    summaries(whole, root)
    (root / "score_receipt.json").write_text(json.dumps(dict(weights=identity, anchor=file_hash(ANCHOR),
        mode="registered physical source files", ancestral_states=ancestor, native_calls_added=0,
        state_interventions=interventions, seeds=list(seeds)), indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--steps", type=int, default=1800)
    p.add_argument("--arms", nargs="+", choices=ARMS + DIRECTED, default=ARMS)
    p.add_argument("--holdout", choices=["numerical_cylinder", "numerical_fsi"])
    p.add_argument("--out", type=Path, default=HERE / "screen")
    a = p.parse_args()
    if a.holdout:
        scope = pd.read_csv(a.out / "source_scope.csv")
        assert a.holdout not in scope["domain"].unique()
        for arm in a.arms:
            for seed in a.seeds:
                path = a.out / f"{arm}_{seed}_{a.steps}_identity.json"
                assert json.loads(path.read_text())["excluded_family"] == a.holdout
    run(a.out, a.seeds, a.steps, a.arms, verify_selected=a.holdout is None)
