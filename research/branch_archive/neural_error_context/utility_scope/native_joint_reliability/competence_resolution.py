"""Decompose the strongest forecast pair's oracle headroom in time and space."""

import json
from pathlib import Path

import pandas as pd
import torch

from analyze_alignment import paired
from direction_data import by_ref, prepare, subsets, tiles
from history_basis import XOnlyCenter, native_defaults, prepare_pair, source_identity
from joint_data import HERE
from kinematics_data import device, digest, physical
from physical_metrics import rows as physical_rows
from readout_data import VALID
from score_directions import IDS


ROOT = HERE / "resolution"
LEVELS = (
    ("window", (1, 2, 3)),
    ("lead", (2, 3)),
    ("patch", (1,)),
    ("lead_patch", ()),
)


def coefficient(dot, energy, dims):
    if dims:
        dot = dot.sum(dims, keepdim=True)
        energy = energy.sum(dims, keepdim=True)
    return (dot / energy.clamp_min(1e-12)).clamp(0, 1)


@torch.inference_mode()
def run():
    device()
    native_defaults()
    net = XOnlyCenter()
    out = []
    for role in VALID:
        source = prepare(role)
        use = subsets(source, role)
        other = by_ref(source["refs"][use])["ordinary_logit"]
        off = 0
        for marks, _, hist, y, *rest in prepare_pair(role, net):
            n = len(marks)
            assert [source["meta"][j] for j in use[off:off+n]] == marks
            next_forecast = tiles(other[off:off+n].cuda())
            step = next_forecast - hist
            target = y - hist
            dot = (step * target).mean(-1)
            energy = step.square().mean(-1)
            base, truth = physical(hist), physical(y)
            for name, dims in LEVELS:
                val = coefficient(dot, energy, dims)
                out.extend(physical_rows(marks, name, base + physical(val[..., None] * step), truth, base))
            off += n
        assert off == len(use)
    raw = pd.DataFrame(out)
    keys = IDS + ["lead", "arm"]
    assert not raw.duplicated(keys).any()
    assert len(raw) == 29760
    ROOT.mkdir(exist_ok=True)
    raw.to_csv(ROOT / "physical_leads.csv.gz", index=False)
    previous = pd.read_csv(HERE / "competence/physical_leads.csv.gz", low_memory=False)
    cross = raw[raw.arm.eq("lead_patch")].merge(previous[previous.arm.eq("oracle")],
        on=IDS + ["lead"], validate="one_to_one")
    assert len(cross) == 7440 and (cross.mse_x - cross.mse_y).abs().max() < 2e-8
    keep = ["role","domain","file","rate","arm"]
    metrics = ["mse","dynamic","mean_field","lag1","lag4"]
    data = pd.concat((raw, previous[previous.arm.isin(("strong_state_history","ordinary_logit"))]))
    files = data.groupby(keep)[metrics].mean().reset_index()
    files.to_csv(ROOT / "files.csv", index=False)
    result = []
    for domain, x in files.groupby("domain"):
        for a, b in (("window","strong_state_history"), ("window","ordinary_logit"), ("lead","window"),
                     ("patch","window"), ("lead_patch","lead"), ("lead_patch","patch")):
            for m in metrics:
                result.append(dict(cohort=domain, arm=a, reference=b, metric=m, **paired(x, m, "arm", a, b)))
    pd.DataFrame(result).to_csv(ROOT / "paired.csv", index=False)
    (ROOT / "receipt.json").write_text(json.dumps(dict(
        code=digest(Path(__file__)), comparison=digest(HERE / "competence/physical_leads.csv.gz"),
        scopes=dict(LEVELS), rows=len(raw), diagnostic_uses_future=True,
        new_native_calls=0, physical_roles={r: source_identity(r) for r in VALID},
    ), indent=2) + "\n")
    print("scored", len(raw), "truth-assisted physical leads across nested resolutions.", flush=True)


if __name__ == "__main__":
    run()
