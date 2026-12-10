"""Measure early error in the image of the half-grid bilinear decoder."""

from pathlib import Path

import pandas as pd
import torch

from audit_projection_limits import upsample_projector
from causal_transport import banks
from fit_dynamic import setup
from fit_phase import GZIP, save
from kinematics_data import digest

from fit_local_transition import HERE

OUT = HERE / "spatial_headroom"


@torch.inference_mode()
def split(residual, meta, scope):
    x = residual.double().cuda()
    h, w = x.shape[-2:]
    py = upsample_projector(h//2, h, x.device)
    px = upsample_projector(w//2, w, x.device)
    early = {"lead1":x[:, :, 0], "lead2":x[:, :, 1], "lag1_to_2":x.diff(dim=2)[:, :, 0],
             "lag1_to_3":x.diff(dim=2)[:, :, 1]}
    reduced = []
    for target, y in early.items():
        representable = py @ y @ px
        remain = y-representable
        dot = (representable*remain).mean((1,2,3))
        assert dot.abs().max()<1e-10
        u, v, z = (j.square().mean((1,2,3)).cpu().numpy() for j in (y,representable,remain))
        angle = (x[:, :, 0]*y).mean((1,2,3)).cpu().numpy()
        reduced.append(meta[["domain","panel","file","input_sha256"]].assign(
            scope=scope,target=target,risk=u,coarse=v,fine=z,dot_first=angle))
    return pd.concat(reduced,ignore_index=True)


if __name__ == "__main__":
    setup()
    OUT.mkdir(exist_ok=True)
    p, _, y, b, identity = banks()
    frames = []
    for rows, fields, q in b:
        frames.append(split(fields["y"]-q.anchor.cpu(), rows, "opened"))
    # The cached source packet is already built for a separate legal audit and
    # carries the same prospectively registered source order.
    from build_relative_source import OUT as FOLDED
    from fit_phase import trusted

    trusted(FOLDED,"folds.csv.gz")
    roster = pd.read_csv(FOLDED/"folds.csv.gz")
    err = (y-p.anchor).cpu()
    assert len(roster)==len(err)
    frames.append(split(err,roster,"source"))
    raw = pd.concat(frames,ignore_index=True)
    raw.to_csv(OUT/"windows.csv.gz",index=False,compression=GZIP)
    k = ["scope","domain","panel","target"]
    report = raw.groupby([*k,"file"])[["risk","coarse","fine","dot_first"]].mean().groupby(level=k).mean()
    energy = report.xs("lead1",level="target").risk.reindex(report.index.droplevel("target")).to_numpy()
    report["coarse_pct"] = 100*report.coarse/report.risk
    report["fine_pct"] = 100*report.fine/report.risk
    report["dot_over_first"] = report.dot_first/energy
    report.reset_index().to_csv(OUT/"summary.csv",index=False)
    save(OUT,code=digest(Path(__file__)),data=identity,truth_bound_only=True,
         updates=0,new_native_denoises=0,new_confirmation_opened=0)
    print(report[["coarse_pct","fine_pct","dot_over_first"]].round(2).to_string(),flush=True)
