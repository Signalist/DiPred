"""Test decoding learned one-frame innovations instead of point corrections."""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from causal_transport import CausalHead, OUT as CAUSAL, banks, fit
from fit_continuous import HERE, STAGES, edges
from fit_dynamic import setup
from fit_phase import GZIP, output_rows, points, save, trusted
from fit_shear_transfer import OUT as SCHEDULE
from kinematics_data import digest
from score_phase import pairs

OUT = HERE / "integrated_pilot"
ARM = "causal_direct"
NAME = "integrated_innovation"
SEED = 42


class IntegratedHead(CausalHead):
    def decode_velocity(self, latent, scale, shape):
        increments = super().decode_velocity(latent, scale, shape)
        return increments.cumsum(2) / math.sqrt(latent.shape[2])


def run():
    import causal_transport

    OUT.mkdir(exist_ok=True)
    p, w, y, books, identity = banks()
    schedule = SCHEDULE / str(SEED)
    trusted(schedule, "draws.csv.gz")
    draw = pd.read_csv(schedule / "draws.csv.gz").source_index.to_numpy().reshape(-1, 8)
    common = CAUSAL / str(SEED)
    trusted(common, f"{ARM}_physical.csv.gz")
    trusted(common, f"{ARM}_edges.csv.gz")
    spec = OUT / "definition.json"
    write(spec, dict(code=digest(Path(__file__)), fit_code=digest(Path(causal_transport.__file__)),
                     protocol=digest(HERE / "INTEGRATED_PROTOCOL.md"), data=identity, seed=SEED,
                     draw=digest(schedule / "draws.csv.gz"), comparator=digest(common / "receipt.json")))
    # Reuse the original optimization and initialization assertions for the alternate decoder.
    original = causal_transport.CausalHead
    causal_transport.CausalHead = IntegratedHead
    try:
        fit(OUT / NAME, p, y, w, draw, ARM, SEED, digest(spec))
    finally:
        causal_transport.CausalHead = original

    out, edge = [], []
    for step in STAGES:
        folder = OUT / NAME
        trusted(folder, f"step{step}.pt")
        net = IntegratedHead(p.features.phase.shared.shape[1]).cuda().eval()
        net.load_state_dict(torch.load(folder / f"step{step}.pt", map_location="cpu", weights_only=True))
        with torch.inference_mode():
            for rows, data, pack in books:
                ix = torch.arange(len(pack.anchor), device=pack.anchor.device)
                pred = torch.cat([net(pack, sel, ARM)[0].cpu() for sel in ix.split(12)])
                base = pack.anchor.cpu()
                assert torch.equal(pred[:, :, 0], base[:, :, 0])
                output_rows(out, rows, NAME, step, SEED, pred, data["y"], base)
                edge.extend(edges(rows, base, pred, data["y"], NAME, step, SEED))
    opened = pd.DataFrame(out)
    changes = pd.concat(edge, ignore_index=True)
    opened.to_csv(OUT / "physical.csv.gz", index=False, compression=GZIP)
    changes.to_csv(OUT / "edges.csv.gz", index=False, compression=GZIP)

    rng = np.random.default_rng(22061)
    dimensions = ["domain", "panel", "checkpoint"]
    base = pd.read_csv(common / f"{ARM}_physical.csv.gz", low_memory=False)
    result = []
    for window in (opened, base):
        assert window.groupby("checkpoint").lead.nunique().eq(20).all()
    a = points(opened)
    b = points(base)
    prev = pd.read_csv(common / f"{ARM}_edges.csv.gz", low_memory=False)
    for keys, eval_rows in a.groupby(dimensions):
        group = dict(zip(dimensions, keys))
        q = b.merge(pd.DataFrame([group]), on=dimensions)
        f, g = [v.groupby("file").mean(numeric_only=True) for v in (eval_rows, q)]
        assert f.index.equals(g.index)
        for metric in ("mse", "first", "early5", "late5", "dynamic", "lag1", "lag4"):
            result.append(dict(**group, metric=metric, **pairs(f, g, metric, rng)))
        for lead in (2, 3, 20):
            f, g = [v[v.lead.eq(lead)].merge(pd.DataFrame([group]), on=dimensions).groupby("file")[["point"]].mean()
                    for v in (changes, prev)]
            assert f.index.equals(g.index)
            result.append(dict(**group, metric=f"lag1_to_{lead}", **pairs(f, g, "point", rng)))
    contrasts = pd.DataFrame(result)
    contrasts.to_csv(OUT / "paired.csv", index=False)
    save(OUT, definition=digest(spec), updates=len(draw), trained=digest(OUT / NAME / "receipt.json"),
         comparator=ARM, new_native_denoises=0, new_confirmation_opened=0)
    print(contrasts.query('domain!="source" and checkpoint==480').round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    setup()
    run()
