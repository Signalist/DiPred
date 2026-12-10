"""Compare same-target signed directions across measured issuance origins."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fit_material import set_device
from kinematics_data import digest
from local_frame import bases, transform
from measured_overlap import IDENT, place
from revision_data import load_roles
from revision_refs import compare_simple

HERE = Path(__file__).resolve().parent
OUT = HERE / "probe"
ROLES = ("fit", "source_selection")


def cosine(a, b):
    a, b = (v.flatten(1) for v in (a, b))
    top = (a * b).sum(-1)
    return top / (a.square().sum(-1) * b.square().sum(-1)).clamp_min(1e-25).sqrt()


def pair_scores(index, data):
    rotation = bases(data["x"])
    table, actual_targets = [], 0
    for role, g in index.groupby("role"):
        files = g.pivot(index="file", columns="shift", values="row")
        for step in (4, 8):
            a, b = (files[s].to_numpy(dtype=np.int64) for s in (0, step))
            meta = place(index, files, a, b, role, step)
            first, second = slice(step, None), slice(None, 20-step)
            y = data["y"][b, :, second]
            assert torch.equal(data["y"][a, :, first], y)
            actual_targets += len(files) * y.size(2)
            for base in ("simple_refit", "ordinary_logit"):
                old = y - data[base][a, :, first]
                current = y - data[base][b, :, second]
                for name, axis in rotation.items():
                    migrated = transform(transform(old, axis[a]), axis[b], inverse=True)
                    before, after = (z - z.mean(dim=2, keepdim=True) for z in (migrated, current))
                    relative = (axis[a]*axis[b]).sum(-1).clamp(-1, 1)
                    record = torch.stack((cosine(migrated, current), cosine(before, after),
                                          (current-migrated).square().flatten(1).mean(1),
                                          relative.acos().flatten(1).mean(1) * (180 / torch.pi),
                                          cosine(old, current)), dim=-1)
                    labels = ["full_cosine", "dynamic_cosine", "copy_mse", "mean_axis_change_degrees", "fixed_full_cosine"]
                    table.append(pd.concat((meta[list(IDENT)], pd.DataFrame(record.cpu().numpy(), columns=labels)),
                                           axis=1).assign(center=base, frame=name))
    return pd.concat(table, ignore_index=True), actual_targets


@torch.inference_mode()
def main():
    set_device()
    OUT.mkdir(exist_ok=True)
    data, index, archive = load_roles(ROLES, ["x", "y", "native", "ordinary_logit", "simple_refit"])
    compare_simple(data)
    index = index.assign(row=np.arange(len(index)))
    axes = bases(data["x"])
    checks = {}
    for name, basis in axes.items():
        src = data["x"][:6]
        basis = basis[:6]
        rotated = transform(src, basis)
        error = float((transform(rotated, basis, inverse=True)-src).abs().max())
        power = float((rotated.square().mean()/src.square().mean()-1).abs())
        norm = float((basis.square().sum(-1)-1).abs().max())
        assert error < 1e-6 and power < 2e-6 and norm < 2e-6
        checks[name] = dict(max_coordinate_roundtrip=error, fraction_energy_error=power, max_axis_norm_error=norm)
    table, count = pair_scores(index, data)
    assert len(table) == 736 and count == 1288
    table.to_csv(OUT / "common_targets.csv", index=False)
    metrics = ["full_cosine", "dynamic_cosine", "copy_mse", "mean_axis_change_degrees"]
    table.groupby(["role", "shift", "center", "frame"])[metrics].mean().to_csv(OUT / "summary.csv")
    receipt = dict(code=digest(Path(__file__)), frame_code=digest(HERE/"local_frame.py"), same_target_frames=count,
                   source=archive, coordinate_checks=checks, native_calls=0, independent_confirmation_opened=0)
    (OUT / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("Compared representations at", count, "real shared physical times", flush=True)


if __name__ == "__main__":
    main()
