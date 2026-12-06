"""Truth-assisted, equal-rank velocity action comparison on the history centre."""

import json
from pathlib import Path

import pandas as pd
import torch

from analyze_alignment import paired
from coverage_splits import CYLINDER, file_table
from direction_data import by_ref, physical, prepare, subsets, tiles
from history_basis import HERE, HISTORY_LIBRARY, XOnlyCenter, native_defaults, prepare_pair, source_identity
from kinematics_data import device, digest
from phase_data import tangent
from readout_data import VALID
from score_differential import trace
from score_directions import projected


def orthogonal(centre, h, library, axes, native):
    basis = []
    for v in [h - centre] + [library[name] - centre for name in HISTORY_LIBRARY]:
        direction, _ = projected(v, basis)
        basis.append(direction)
    fr, fs = tangent(centre)
    curve = tangent(fr)[0] + tangent(fs)[1]
    a, yes = projected(native - centre, basis + list(axes))
    b, also = projected(curve, basis + list(axes))
    return a, b, yes & also


def fitted_action(residual, geometry, limit):
    v = torch.stack(geometry, -1)
    g = v.transpose(-1, -2) @ v / v.shape[-2]
    target = (v * residual[..., None]).mean(-2)[..., None]
    step = g.abs().sum(-1).amax(-1).clamp_min(1.e-10).reciprocal()[..., None, None]
    bound = limit[:, None, ..., None, None]
    z = torch.zeros_like(target)
    for _ in range(60):
        z = (z - step * (g @ z - target)).clamp(-bound, bound)
    return (v @ z).squeeze(-1)


@torch.inference_mode()
def run():
    device()
    native_defaults()
    centre = XOnlyCenter()
    data = []
    cover = set()
    for role in VALID:
        raw = prepare(role)
        ids = subsets(raw, role)
        cursor = 0
        for meta, _, c, truth, h, library, scale, axes, active, _, _, _ in prepare_pair(role, centre):
            subset = [i for i, m in enumerate(meta) if m["domain"] in (CYLINDER, "source")]
            j = cursor + len(meta)
            batch = ids[cursor:j]
            cursor = j
            if not subset:
                continue
            s = subset
            lib = {k: v[s] for k, v in library.items()}
            q = tiles(by_ref(raw["refs"][[batch[k] for k in s]])["native"].cuda())
            a, b, ok = orthogonal(c[s], h[s], lib, tuple(v[s] for v in axes), q)
            key = active[s] & ok
            u, v = [z[s] * key for z in axes]
            w, p = a * key, b * key
            risks = (("history2", (u, v)), ("native2", (u, w)),
                     ("history3", (u, v, p)), ("native3", (u, v, w)))
            base, y = physical(c[s]), physical(truth[s])
            blank = torch.zeros_like(base)
            marks = [dict(meta[i], active=float(f)) for i, f in zip(s, key.float().mean((1, 2, 3, 4)))]
            cover.update((r["domain"], r["file"]) for r in marks)
            data.extend(trace(marks, "anchor", base, y, base, blank, blank))
            for arm, ds in risks:
                update = physical(fitted_action(truth[s] - c[s], ds, scale[s]))
                data.extend(trace(marks, arm, base + update, y, base, blank, update))
        assert cursor == len(ids)
    dense = pd.DataFrame(data)
    root = HERE / "action_space"
    root.mkdir(exist_ok=True)
    dense.to_csv(root / "physical_leads.csv.gz", index=False)
    keys = ["role", "domain", "file", "rate", "arm"]
    raw = dense.groupby(keys)[["mse", "dynamic", "lag1", "lag4", "energy", "dot", "active"]].mean().reset_index()
    raw.to_csv(root / "files.csv", index=False)
    subsets_ = list(raw.groupby("domain")) + [
        (f"rate{rate}", v) for rate, v in raw[raw.domain.eq(CYLINDER)].groupby("rate")
    ]
    report = []
    for cohort, table in subsets_:
        for target, reference in (("history2", "anchor"), ("native2", "history2"),
                                  ("history3", "history2"), ("native3", "history2"),
                                  ("native3", "history3")):
            for metric in ("mse", "dynamic", "lag1", "lag4"):
                m = paired(table, metric, "arm", target, reference)
                report.append(dict(cohort=cohort, arm=target, reference=reference, metric=metric, **m))
    pd.DataFrame(report).to_csv(root / "paired.csv", index=False)
    (root / "identity.json").write_text(json.dumps(dict(
        scorer=digest(Path(__file__)), cohorts={r: source_identity(r) for r in VALID},
        truth_diagnostic_only=True, new_native_evaluations=0, evaluation_files=len(cover),
        rows=len(dense),
    ), indent=2) + "\n")
    print("Scored", len(dense), "non-deployable action diagnostic lead rows.")


if __name__ == "__main__":
    run()
