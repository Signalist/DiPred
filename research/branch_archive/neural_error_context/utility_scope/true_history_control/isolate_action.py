"""Locate missed third-axis MSE using offline optimal coefficients and frozen first axes."""

import json

import pandas as pd
import torch

from analyze_alignment import paired
from history_basis import HERE, XOnlyCenter, native_defaults
from kinematics_data import device, digest, physical
from learn_action import fields, identity
from readout_data import VALID
from score_action import load_head
from score_directions import IDS


ARMS = ("history3_query", "native3")
SCOPES = ("all", "high_near", "high_blocked")


@torch.inference_mode()
def run():
    device()
    native_defaults()
    out = HERE / "learned_action"
    heads = {(scope, arm): load_head(out / f"{scope}_42", arm) for scope in SCOPES for arm in ARMS}
    history = XOnlyCenter()
    high = json.loads((HERE / "screen/gap3_near/selection.json").read_text())["query_files"]
    data = []
    for role in VALID:
        for rows, centre, y, scale, context, features in fields(role, history):
            for scope in SCOPES:
                ids = [i for i, r in enumerate(rows) if (r["domain"] == "source" or
                       (r["domain"] == "numerical_cylinder" and (scope == "all" or r["file"] in high)))]
                if not ids:
                    continue
                cs, target, limit, ct = centre[ids], y[ids], scale[ids], context[ids]
                for arm in ARMS:
                    axes, local = features[arm]
                    x, v, w = (a[ids] for a in axes)
                    net, _ = heads[scope, arm]
                    z, _ = net(ct, local[ids], limit, 0)
                    first = z[..., 0, None] * x + z[..., 1, None] * v
                    if arm == "history3_query":
                        common = first
                    first_error = target - cs - first
                    common_error = target - cs - common
                    norm = w.square().mean(-1)

                    def oracle(residual):
                        available = (w * residual).mean(-1)
                        return (available / norm.clamp_min(1e-12)).clamp(-limit[:, None], limit[:, None])

                    theirs = z[..., 2]
                    fitted = first_error - theirs[..., None] * w
                    feasible = first_error - oracle(first_error)[..., None] * w
                    common_fit = common_error - oracle(common_error)[..., None] * w
                    physical_mse = [physical(v).square().mean((1, 3, 4)) for v in
                                    (target - cs, first_error, fitted, feasible, common_error, common_fit)]
                    energy = physical(theirs[..., None] * w).square().mean((1, 3, 4))
                    dot = (physical(first_error) * physical(theirs[..., None] * w)).mean((1, 3, 4))
                    chance = oracle(first_error)
                    signed = (norm > 0) & (chance.abs() > 1e-7)
                    sign_matches = (signed & (chance * theirs > 0)).sum((2, 3))
                    sign_count = signed.sum((2, 3))
                    block = torch.stack([*physical_mse, energy, dot, sign_matches, sign_count], -1).cpu()
                    labels = ("centre", "drop_third", "deployed", "oracle_third", "common_first_two",
                              "common_oracle_third", "third_energy", "third_dot", "sign_hits", "sign_total")
                    for j, i in enumerate(ids):
                        data.extend(dict(rows[i], scope=scope, arm=arm, lead=k + 1,
                                         **dict(zip(labels, vals))) for k, vals in enumerate(block[j].tolist()))
    raw = pd.DataFrame(data)
    assert not raw.duplicated(IDS + ["scope", "arm", "lead"]).any()
    assert (raw.oracle_third <= raw.deployed + 1e-8).all()
    assert (raw.common_oracle_third <= raw.common_first_two + 1e-8).all()
    assert (raw.deployed - raw.drop_third - raw.third_energy + 2 * raw.third_dot).abs().max() < 1e-8
    raw.to_csv(out / "third_isolation_leads.csv.gz", index=False)
    results = []
    columns = ["role", "domain", "file", "rate", "arm"]
    for (scope, domain), g in raw.groupby(["scope", "domain"]):
        files = g.groupby(columns).mean(numeric_only=True).reset_index()
        for arm, v in files.groupby("arm"):
            total = v.sign_total.sum()
            values = [(label, float(v[label].mean())) for label in labels if not label.startswith("sign")]
            for label, risk in values:
                results.append(dict(scope=scope, cohort=domain, arm=arm, quantity=label, value=risk))
            results.append(dict(scope=scope, cohort=domain, arm=arm, quantity="sign_match_fraction",
                                value=float(v.sign_hits.sum() / total)))
        for k in ("drop_third", "deployed", "oracle_third", "common_oracle_third"):
            results.append(dict(scope=scope, cohort=domain, arm="native3", quantity=k + "_paired_gain",
                                value=paired(files, k, "arm", *reversed(ARMS))["gain"]))
    pd.DataFrame(results).to_csv(out / "third_isolation_summary.csv", index=False)
    (out / "third_isolation_receipt.json").write_text(json.dumps(dict(
        true_future_used_for_offline_coefficients_only=True,
        code=digest(HERE / "isolate_action.py"), inputs={r: identity(r) for r in VALID},
        arms=list(ARMS), rows=len(raw), weights={f"{s}_{a}": rec["weight"]
        for (s, a), (_, rec) in heads.items()}), indent=2) + "\n")
    print(len(raw), "offline third-axis decomposition lead rows", flush=True)


if __name__ == "__main__":
    run()
