"""Screen lead-dependent selection of physically ordered subwindows on one reached trajectory."""
import argparse

import pandas as pd
import torch
import torch.nn.functional as F

from flow import CHECKPOINT
from .data import ROOT
from .parent_error_state import Trajectories
from .residual_change_data import segments
from .simple_res_correspondence import Correspondence
from .simple_res_pool_long import paths
from .simple_res_velocity import sources

TAG = "adaptive_temporal_pool_probe"
R = ROOT / "results"
TILTS = (-3., -2., -1., 0., 1., 2., 3.)


def load_reaching(seed, std):
    model = Correspondence(seed, "pool_fixed", std).cuda()
    selected = torch.load(paths("pool_fixed", seed)[0], map_location="cpu")
    model.load_state_dict(selected["model"])
    return model.eval().requires_grad_(False)


def candidates(src, ranked):
    parts = segments(src)
    order = parts.sort(dim=2).values if ranked else parts
    positions = order.new_tensor([-1., -1./3, 1./3, 1.])
    tilt = order.new_tensor(TILTS)
    weight = torch.softmax(tilt[:, None]*positions, dim=-1)
    filtered = torch.einsum("xt,bcthw->bxchw", weight, order)
    return filtered - parts.mean(2).unsqueeze(1)


def oracle(physical, residual, side):
    # Group exact changes in velocity MSE inside each tile and lead segment.
    local = 2*residual[:, None]*physical-physical.square()
    gain = local.unflatten(3, (4, 5)).mean(4)
    n, k, c, t, h, w = gain.shape
    tiles = F.avg_pool2d(gain.reshape(n, k*c*t, h, w), side).reshape(n, k, c, t, -1)
    constant = tiles.mean(3).amax(dim=1).mean((1, 2))
    varying = tiles.amax(dim=1).mean((1, 2, 3))
    assert torch.all(varying >= constant-1.e-6)
    return constant, varying


@torch.inference_mode()
def collect(seed, role, std):
    data = Trajectories(seed, role, std)
    net = load_reaching(seed, std)
    rows = []
    for j in range(1, 10):
        for ids in torch.arange(len(data.cases), device="cuda").split(8):
            x, _, _, _, _, remaining = data.batch(ids, j)
            old, previous_correction, raw, _ = x.chunk(4, 1)
            history = (old+previous_correction*data.input_units).contiguous()
            moments = []

            def observe(_, displacement, gain, __):
                moments.append((displacement, gain))
            net.observe = observe
            try:
                net(history, raw)
            finally:
                net.observe = None
            assert len(moments) == 2
            velocities = sources(history, raw, "pool_fixed")
            for ranked in (False, True):
                units = data.input_units.unsqueeze(1)
                first, second = [candidates(source, ranked).unsqueeze(3)*gain.unsqueeze(1)*units
                                 for source, (_, gain) in zip(velocities, moments)]
                target = remaining.square().mean((1, 2, 3, 4))
                for control in ("tied", "independent"):
                    if control == "tied":
                        delta = first+second
                    else:
                        delta = (first.unsqueeze(2)+second.unsqueeze(1)).flatten(1, 2)
                    for side in (4, 8):
                        window, varying = oracle(delta, remaining, side)
                        for i, values in zip(ids.tolist(), torch.stack((target, window, varying), 1).tolist()):
                            file, origin, re = data.cases[i]
                            rows.append(dict(seed=seed, role=role, file=file, origin=origin, condition=re, t=20*j,
                                order="ranked" if ranked else "ordered", control=control, tile=side, base=values[0],
                                constant=values[1], lead_dependent=values[2]))
                    del delta
    return pd.DataFrame(rows)


def summary(rows):
    out = []
    fields = ["base", "constant", "lead_dependent"]
    for (seed, role, order, control, tile), g in rows.groupby(["seed", "role", "order", "control", "tile"]):
        for lo, hi in ((21, 40), (21, 200), (161, 200)):
            part = g[(g.t>=lo-1)&(g.t<hi)]
            levels = part.groupby(["condition", "file"])[fields].mean().groupby(level=0).mean()
            for re, v in [("equal_Re", levels.mean()), *levels.iterrows()]:
                out.append(dict(seed=seed, role=role, order=order, tile=tile, condition=re, control=control, lo=lo, hi=hi,
                    constant_pp=100*v.constant/v.base, lead_dependent_pp=100*v.lead_dependent/v.base,
                    added_lead_pp=100*(v.lead_dependent-v.constant)/v.base))
    table = pd.DataFrame(out)
    table.to_csv(R / f"{TAG}_summary.csv", index=False)
    print(table.query('role=="dev" and condition=="equal_Re"').round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    from reliability.backbone import configure
    configure()
    parser = argparse.ArgumentParser()
    parser.add_argument("--roles", nargs="+", choices=("dev", "fit"), default=("dev",))
    args = parser.parse_args()
    native_std = torch.load(CHECKPOINT, map_location="cpu")["normalization"]["std"].cuda()
    table = pd.concat([collect(seed, role, native_std) for seed in (42, 7) for role in args.roles])
    table.to_csv(R / f"{TAG}_files.csv.gz", index=False)
    summary(table)
