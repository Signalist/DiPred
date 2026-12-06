"""Train and score the material-coordinate state using the registered residual-state trainer."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from kinematics_data import HERE, FIT, VALID, data, device, digest, physical
from fit_probe import retained
from material_state import ARMS, MaterialState, model_inputs
from episode_data import load_episode, ANCHOR
from fit_cadence import IDS
from score_differential import trace
from score_adaptation import summaries

FOCUS = ("material", "eulerian", "reverse_material")
REFS = ("native", "simple_refit", "strong_direct", "strong_H", "strong_state", "strong_state_history",
        "ordinary_ridge", "ordinary_logit", "fforma6", "empirical", "adapt_matrix", "adapt_amortized")
CAUSAL_RUNNER = HERE.parent / "signed_transfer" / "fit_signed.py"


def dataset(role):
    pool = load_episode(role)
    kin = data(role)
    assert pool["meta"] == kin["meta"], role
    n = len(pool["meta"])
    return {**pool, "kinematics": kin["native_extra"][:, 0, :, :, :14],
            "support_cross": pool["cross"].reshape(n, 6, 4, 4, 8, 4).mean(2).movedim(1, 3).reshape(n, 4, 8, 24)}


def write_receipt(path, role, **keywords):
    contents = json.loads(path.read_text())
    contents.update(material_code=digest(HERE / "material_state.py"), runner=digest(Path(__file__)),
                    kinematics=digest(HERE / "kinematics_data.py"), frozen_center=digest(ANCHOR),
                    observed_support={r: digest(HERE.parent / "direction_adaptation" / f"{r}_identity.json")
                                      for r in FIT + VALID}, fitted_scope=role, **keywords)
    path.write_text(json.dumps(contents, indent=2) + "\n")


def fit(scope, arms, seeds, steps, dest=None):
    spec = importlib.util.spec_from_file_location("fit_material_state", CAUSAL_RUNNER)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.Innovation = MaterialState
    runner.model_inputs = model_inputs
    join = runner.join

    def merge(packs, roles):
        base, meta = join(packs, roles)
        for key in ("kinematics", "support_cross"):
            base[key] = torch.cat([packs[r][key] for r in roles]).cuda()
        return base, meta

    def subset(role):
        pack = dataset(role)
        meta = pack["meta"]
        ix = retained(pd.DataFrame(meta), scope)
        return {k: [meta[i] for i in ix] if k == "meta" else
                v[ix] if isinstance(v, torch.Tensor) and len(v) == len(meta) else v
                for k, v in pack.items()}

    runner.join = merge
    runner.load = subset
    out = dest or HERE / f"material_{scope}"
    for seed in seeds:
        runner.run(out, arms, seed, steps)
        for arm in arms:
            write_receipt(out / f"{arm}_{seed}_{steps}_identity.json", scope, observed_prefix_only=True)


def nets_from(root, arms, seeds, steps):
    weights = {}
    nets = {}
    for seed in seeds:
        for arm in arms:
            p = root / f"{arm}_{seed}_{steps}.pt"
            doc = json.loads((root / f"{arm}_{seed}_{steps}_identity.json").read_text())
            assert digest(p) == doc["checkpoint_sha"], p
            weights[p.name] = doc["checkpoint_sha"]
            state = torch.load(p, map_location="cpu")
            net = MaterialState(state["width"], arm).cuda().eval().requires_grad_(False)
            net.load_state_dict(state["weight"])
            nets[arm, seed] = net
    return weights, nets


@torch.inference_mode()
def score(scope, arms, seeds, steps, dest=None):
    device()
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    root = dest or HERE / f"material_{scope}"
    weights, models = nets_from(root, arms, seeds, steps)
    rows = []
    latents = []
    for role in VALID:
        data_p = dataset(role)
        for at in range(0, len(data_p["meta"]), 16):
            sl = slice(at, at+16)
            fields = {k: data_p[k][sl].cuda() for k in ("mag", "odd", "u", "unit", "kinematics",
                      "support_cross", "h", "y")}
            H, y = [physical(fields[k]) for k in ("h", "y")]
            zero = torch.zeros_like(H)
            for (arm, seed), net in models.items():
                meta = [dict(f, seed=seed) for f in data_p["meta"][sl]]
                inputs = model_inputs(fields, slice(None), arm)
                d, state = net(*inputs, details=True)
                delta = physical(d)
                rows.extend(trace(meta, arm, H+delta, y, H, zero, delta))
                latents.extend(dict(f, arm=arm, variance=float(v)) for f, v in zip(
                    meta, state.flatten(1).var(1).cpu().tolist()))
                if arm == "material":
                    for stamp in ("eulerian", "reverse_material"):
                        change = physical(net(*inputs, mode=stamp))
                        rows.extend(trace(meta, f"same_weights_{stamp}", H+change, y, H, zero, change))
    raw = pd.DataFrame(rows)
    # Check selected fit receipts on precisely the validation files used in the fit.
    for arm, seed in models:
        check = raw[raw.arm.eq(arm) & raw.seed.eq(seed)].groupby(IDS).mse.mean()
        path = root / f"{arm}_{seed}_{steps}_windows.csv.gz"
        selected = pd.read_csv(path).set_index(IDS).mse
        actual = check.reindex(selected.index)
        np.testing.assert_allclose(actual, selected, rtol=4e-5, atol=2e-8, err_msg=str(path))
    reference = HERE.parent / "direction_adaptation" / "screen" / "physical_leads.csv.gz"
    old = pd.read_csv(reference, low_memory=False).query("seed == 42")
    old = old[old.arm.isin(REFS)]
    assert not raw.duplicated(IDS+["seed","arm","lead"]).any()
    combined = pd.concat([raw, *[old.assign(seed=s) for s in seeds]])
    summaries(combined, root)
    raw.to_csv(root / "physical_leads.csv.gz", index=False)
    pd.DataFrame(latents).to_csv(root / "state_by_window.csv.gz", index=False)
    (root / "scores.json").write_text(json.dumps(dict(weights=weights, reference=digest(reference),
        calls_added=0, frozen_center=digest(ANCHOR)), indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("fit", "score"))
    p.add_argument("--scope", choices=("all", "cylinder_high"), default="all")
    p.add_argument("--arms", nargs="+", choices=ARMS)
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--dest", type=Path)
    args = p.parse_args()
    arms = args.arms or (ARMS if args.scope == "all" else FOCUS)
    (fit if args.action == "fit" else score)(args.scope, arms, args.seeds, args.steps, args.dest)
