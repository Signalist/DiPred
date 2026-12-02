"""Compare explicit signed state and equally sized direct heads on common reached histories."""
import argparse
import json

import numpy as np
import pandas as pd
import torch

from flow import CHECKPOINT, sha
from .parent_error_state import ARMS, R, SEEDS, STEPS, TAG, Trajectories, build, paths

KEYS = ["condition", "file", "origin", "t"]
FIELDS = ["mse", "base", "within", "base_within", "state_mse", "state_base", "state_within",
          "state_base_within", "change_mse", "change_base", "boundary_mse", "boundary_base"]
PERIODS = ((21, 40), (21, 200), (161, 200))


def advantage(candidate, reference):
    return 100*(1-candidate/reference)


def run_summary(widths, seeds, roles):
    rows, pairs = [], []
    for width in widths:
        for seed in seeds:
            for role in roles:
                cases = [(arm, "normal") for arm in ARMS]
                if role == "dev":
                    cases += [("joint", "clear"), ("joint", "flip")]
                data = {}
                for arm, action in cases:
                    tag = f"{TAG}_{arm}_{seed}_w{width}_{role}_{action}"
                    table = pd.read_csv(R / f"{tag}.csv.gz")
                    names = table.file.nunique()
                    assert names == (12 if role == "dev" else 46)
                    assert len(table) == (216 if role == "dev" else 1656)
                    assert table.groupby(KEYS).size().eq(1).all()
                    assert table.weight_sha256.unique().tolist() == [sha(paths(arm, seed, width)[0])]
                    data[arm if action=="normal" else f"{arm}@{action}"] = table
                joint = data["joint"]
                for arm, table in data.items():
                    matched = table.merge(joint[KEYS + FIELDS], on=KEYS, suffixes=("", "_joint"),
                                          validate="one_to_one")
                    assert len(matched) == len(joint) == len(table)
                    for label in ("base", "base_within", "state_base", "state_base_within", "change_base", "boundary_base"):
                        assert np.array_equal(matched[label], matched[label+"_joint"])
                    for lo, hi in PERIODS:
                        d = matched[(matched.t >= lo-1) & (matched.t < hi)]
                        columns = FIELDS + [key+"_joint" for key in FIELDS]
                        files = d.groupby(["condition", "file"])[columns].mean()
                        levels = files.groupby(level=0).mean()
                        if (lo,hi) == (21,200):
                            pairs.append(files[["mse_joint", "mse"]].assign(seed=seed, role=role, width=width, arm=arm).reset_index())
                        for re, v in [("equal_Re", levels.mean()), *levels.iterrows()]:
                            # Only the supervised parent estimates have physical error units.
                            state_metrics = {}
                            if arm != "direct":
                                state_metrics = dict(state_gain_pct=advantage(v.state_mse,v.state_base),
                                    state_wave_pct=advantage(v.state_within,v.state_base_within),
                                    joint_vs_arm_state_pct=advantage(v.state_mse_joint,v.state_mse),
                                    change_gain_pct=advantage(v.change_mse,v.change_base),
                                    boundary_gain_pct=advantage(v.boundary_mse,v.boundary_base),
                                    joint_vs_arm_change_pct=advantage(v.change_mse_joint,v.change_mse),
                                    joint_vs_arm_boundary_pct=advantage(v.boundary_mse_joint,v.boundary_mse))
                            rows.append(dict(seed=seed, role=role, width=width, arm=arm, condition=re, lo=lo, hi=hi,
                                gain_vs_reaching_pct=advantage(v.mse,v.base),
                                wave_vs_reaching_pp=100*(v.base_within-v.within)/v.base,
                                joint_vs_arm_pct=advantage(v.mse_joint,v.mse), **state_metrics))
    report = pd.DataFrame(rows)
    report.to_csv(R / f"{TAG}_summary.csv", index=False)
    paired = []
    for (role, width, arm), group in pd.concat(pairs).groupby(["role", "width", "arm"]):
        files = group.groupby(["condition", "file"])[["mse_joint", "mse"]].mean()
        assert (len(files), len(group)) == ((12, 12*len(seeds)) if role=="dev" else (46, 46*len(seeds)))
        rng = np.random.default_rng(7218)
        replicas = []
        for _, re in files.groupby(level=0):
            array = re.to_numpy()
            indices = rng.integers(len(array), size=(10000, len(array)))
            replicas.append(array[indices].mean(axis=1))
        one, other = np.mean(replicas, axis=0).T
        lo, hi = np.percentile(advantage(one, other), (2.5, 97.5))
        mean = files.groupby(level=0).mean().mean()
        paired.append(dict(role=role, width=width, arm=arm, joint_vs_arm_pct=advantage(mean.mse_joint,mean.mse),
                           p025=lo, p975=hi, better=int((files.mse_joint < files.mse).sum()), files=len(files)))
    table = pd.DataFrame(paired)
    table.to_csv(R / f"{TAG}_paired.csv", index=False)
    print(table.query('arm!="joint"').round(4).to_string(index=False), flush=True)
    print(report.query('role=="dev" and condition=="equal_Re" and lo==21 and hi==200')
          [["seed","width","arm","gain_vs_reaching_pct","state_gain_pct","state_wave_pct",
            "change_gain_pct","boundary_gain_pct"]].round(4).to_string(index=False), flush=True)


def audit(seeds, widths):
    native_std = torch.load(CHECKPOINT, map_location="cpu")["normalization"]["std"].cuda()
    output = []
    for seed in seeds:
        dev = Trajectories(seed, "dev", native_std)
        inputs, target, *_ = dev.batch(torch.as_tensor([0], device="cuda"), 1)
        inputs.requires_grad_()
        for width in widths:
            n_params = set()
            for arm in ARMS:
                best, resume, curve = paths(arm, seed, width)
                saved = torch.load(best, map_location="cpu")
                checkpoint = torch.load(resume, map_location="cpu")
                curve = pd.read_csv(curve)
                assert len(curve)==4 and curve.step.iloc[-1]==STEPS
                assert saved["step"] == int(curve.loc[curve.mse.idxmin(), "step"])
                assert checkpoint["optimizer"]["state"] and checkpoint["step"] == STEPS
                assert saved["config"]["source_sha"] == sha(R.parent/"parent_error_state.py")
                assert saved["config"]["dev"] == dev.digest
                net = build(width, arm, seed)
                net.load_state_dict(saved["model"])
                net.eval()
                parameters = sum(p.numel() for p in net.parameters())
                n_params.add(parameters)
                candidate, state = net(inputs)
                sensitivity, = torch.autograd.grad(state.square().mean(), inputs, retain_graph=True)
                forecast_state_grad, = torch.autograd.grad((candidate-target).square().mean(), state)
                current_norm = float(sensitivity[:, 4:].norm())
                assert (current_norm > 0) if arm!="parent" else (current_norm == 0)
                assert float(forecast_state_grad.norm()) > 0
                output.append(dict(seed=seed, width=width, arm=arm, params=parameters, best_step=saved["step"],
                    train_seconds=checkpoint["seconds"], state_gradient_from_current=current_norm,
                    forecast_gradient_from_state=float(forecast_state_grad.norm()), weights_sha256=sha(best)))
            assert len(n_params)==1
    (R / f"{TAG}_audit.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    from reliability.backbone import configure
    configure()
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("summary", "audit"))
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--widths", nargs="+", type=int, default=(12,24))
    parser.add_argument("--roles", nargs="+", choices=("fit", "dev"), default=("fit","dev"))
    args = parser.parse_args()
    if args.task == "audit":
        audit(args.seeds, args.widths)
    else:
        run_summary(args.widths, args.seeds, args.roles)
