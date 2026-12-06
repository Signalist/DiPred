"""Score actual physical forecasts and the bounded truth-projection diagnostic."""
import argparse
import json

import numpy as np
import pandas as pd
import torch

from fit_probe import ARMS, SCOPES, ProjectionProbe, batch, retained
from fit_cadence import IDS
from kinematics_data import HERE, VALID, FIT, data, device, digest, physical
from score_differential import trace
from score_adaptation import summaries

REFERENCES = ("native", "simple_refit", "strong_direct", "linear", "strong_H", "strong_state",
              "strong_state_history", "ordinary_ridge", "ordinary_logit", "fforma6", "empirical",
              "persistence", "past_mean", "adapt_matrix", "adapt_amortized", "adapt_displaced", "adapt_history")
PROBES = ("oracle_native", "oracle_history")


def load(root, arm, seed, steps):
    name = f"{arm}_{seed}_{steps}"
    path = root / (name + ".pt")
    doc = json.loads((root / (name + ".json")).read_text())
    assert digest(path) == doc["checkpoint"], path
    pack = torch.load(path, map_location="cpu")
    model = ProjectionProbe().cuda().eval().requires_grad_(False)
    model.load_state_dict(pack["weights"])
    return model, doc


def foretrace(meta, name, amplitude, signed, direction, center, y):
    update = physical(amplitude[..., None] * direction)
    pred = center + update
    rows = trace(meta, name, pred, y, center, torch.zeros_like(y), update)
    excess = amplitude.square() - 2 * amplitude * signed
    expected = (center - y).square().mean((1, 2, 3, 4)) + excess.mean((1, 2, 3))
    actual = (pred - y).square().mean((1, 2, 3, 4))
    torch.testing.assert_close(actual, expected, rtol=4e-5, atol=3e-10)
    assert (update.square().mean((1,2,3,4)) - amplitude.square().mean((1,2,3))).abs().max() < 2e-7
    return rows


def summary_space(packs, roles):
    return pd.concat([pd.DataFrame(packs[role]["meta"]).join(
        pd.DataFrame(packs[role]["summary"].cpu().numpy()).add_prefix("kin_"))
        for role in roles], ignore_index=True)


def coverage(training, validation, scope):
    columns = training.filter(regex=r"^kin_").columns.tolist()
    ids = retained(training, scope)
    tr = training.iloc[ids].groupby(["domain", "file", "rate"])[columns].median()
    x = tr.to_numpy()
    location = np.median(x, axis=0)
    scale = np.maximum(np.quantile(x, .75, axis=0)-np.quantile(x, .25, axis=0), .04)
    y = validation[columns].to_numpy()
    delta = ((y[:, None] - x[None]) / scale).clip(-20, 20)
    k = np.sqrt((delta**2).mean(-1))
    whole = k.min(1)
    conditional = []
    tags = tr.index.get_level_values("domain").to_numpy()
    for i, label in enumerate(validation.domain):
        mask = tags == label
        conditional.append(k[i, mask].min() if mask.any() else np.nan)
    return validation[IDS].assign(fit_scope=scope, coverage_distance=whole,
                                  same_domain_coverage_distance=conditional)


@torch.inference_mode()
def run(scopes, seeds, steps):
    device()
    torch.backends.cuda.matmul.allow_tf32 = False
    packs = {r: data(r) for r in VALID}
    trainpacks = {r: data(r) for r in FIT}
    trainmeta = summary_space(trainpacks, FIT)
    valmeta = summary_space(packs, VALID)
    del trainpacks

    previous = HERE.parent / "direction_adaptation" / "screen" / "physical_leads.csv.gz"
    references = pd.read_csv(previous, low_memory=False)
    references = references[references.arm.isin(REFERENCES) & references.seed.eq(42)]
    for scope in scopes:
        root = HERE / scope
        coverage(trainmeta, valmeta, scope).to_csv(root / "coverage.csv.gz", index=False)
        output = []
        record = {}
        for seed in seeds:
            nets = {arm: load(root, arm, seed, steps) for arm in ARMS}
            record[str(seed)] = {k: d["checkpoint"] for k, (_, d) in nets.items()}
            for role, p in packs.items():
                assert {r: p["receipt"] for r in [role]} == {role: next(iter(nets.values()))[1]["data"][role]}
                n = len(p["meta"])
                for i in range(0, n, 24):
                    j = slice(i, min(i+24,n))
                    rows = [dict(r, seed=seed) for r in p["meta"][j]]
                    device_data = {k: v[j].cuda() for k, v in p.items() if isinstance(v, torch.Tensor)}
                    center, y = [physical(device_data[k]) for k in ("center", "y")]
                    for arm, (net, _) in nets.items():
                        axis = "history" if arm == "history" else "native"
                        b, unit, sign = batch(device_data, slice(None), arm)
                        a, _ = net(b, unit)
                        output.extend(foretrace(rows, arm, a, sign, device_data[f"{axis}_direction"], center, y))
                    for axis in ("native", "history"):
                        unit, sig, direction = [device_data[f"{axis}_{k}"] for k in ("unit", "signed", "direction")]
                        bound = 2*unit
                        a = torch.maximum(-bound, torch.minimum(bound, sig))
                        output.extend(foretrace(rows, f"oracle_{axis}", a, sig, direction, center, y))
        raw = pd.DataFrame(output)
        raw.to_csv(root / "physical_leads.csv.gz", index=False)
        signatures = raw[raw.arm.eq("kinematic")][IDS+["lead"]].drop_duplicates()
        anchor = references[references.arm.eq("strong_H")][IDS+["lead"]]
        assert len(anchor.merge(signatures, on=IDS+["lead"], validate="one_to_one")) == len(anchor) == len(signatures)
        all_scores = pd.concat([raw, *[references.assign(seed=seed) for seed in seeds]], ignore_index=True)
        summaries(all_scores, root)
        (root / "score.json").write_text(json.dumps(dict(source_priors=digest(previous), checkpoints=record,
                new_native_calls=0, seeds=seeds, reference_score_windows=len(anchor)//20,
                physical_projection_check=True), indent=2) + "\n")
        print(scope, len(raw), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scopes", nargs="+", choices=SCOPES, default=SCOPES)
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--steps", type=int, default=1200)
    a = p.parse_args()
    run(a.scopes, a.seeds, a.steps)
