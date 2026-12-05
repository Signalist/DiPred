"""Reissue frozen DiPred autonomous paths on the original origins and compare the archived fields."""
import json
import time

import numpy as np
import pandas as pd
import torch
from research.cross_backbone_residual import rollout as block
from research.cross_backbone_residual import long_fit
from research.cross_backbone_residual.data import CACHE as PARENT_CACHE, OUT as PARENT, predictor
from .common import OUT, configure, digest, receipt, rows


@torch.inference_mode()
def main():
    configure()
    net = predictor("dipred")
    short_path = block.FOLDER / "dipred-spatial_none-0-ridge.pt"
    long_path = long_fit.FOLDER / "dipred.pt"
    assert digest(short_path) == json.loads((PARENT / "spatial-lock.json").read_text())[short_path.name]
    assert digest(long_path) == json.loads((PARENT / "rollout-trained-lock.json").read_text())["dipred"]
    short = block.LinearHead(torch.load(short_path)).cuda().eval()
    long = torch.load(long_path, map_location="cuda")
    records, tickets = [], []
    for role in ("dev", "test"):
        files = [r["file"] for r in rows(role)]
        for stage, stride in (("rollout", 20), ("rollout", 1), ("rollout-trained", 20)):
            prefix = PARENT / f"{stage}-receipts-{role}-dipred.csv"
            ticket = pd.read_csv(prefix)
            if stage == "rollout":
                ticket = ticket[ticket.stride == stride]
            ticket = ticket.set_index(["file", "origin"])
            for origin in block.ORIGINS:
                for start in range(0, len(files), 6):
                    group = files[start:start+6]
                    inputs = torch.stack([block.observed(f, origin) for f in group]).cuda()
                    torch.cuda.synchronize()
                    tick = time.perf_counter()
                    if stage == "rollout":
                        issued = block.forecast(inputs, net, short, stride)
                    else:
                        issued = long_fit.issue(inputs, net, long)
                    torch.cuda.synchronize()
                    seconds = time.perf_counter() - tick
                    for i, file in enumerate(group):
                        p = np.stack([x[i].cpu().numpy() for x in issued.values()])
                        sha = receipt(p)
                        name = f"{file}-{origin}" + (f"-{stride}" if stage == "rollout" else "") + ".npy"
                        archive = PARENT_CACHE / stage / role / "dipred" / name
                        assert digest(archive) == ticket.loc[(file, origin), "sha256"]
                        old = np.load(archive, mmap_mode="r")
                        difference = float(np.max(np.abs(p - old)))
                        np.testing.assert_allclose(p, old, atol=1e-6, rtol=1e-6)
                        truth = torch.cat([block.observed(file, origin + lead)
                                           for lead in range(20, 201, 20)], dim=1).numpy()
                        assert np.isfinite(p).all()
                        e = np.square(p.astype(float) - truth).mean(axis=(-2, -1))
                        tickets.append(dict(role=role, file=file, origin=origin, stage=stage, stride=stride,
                            issued=sha, archived=ticket.loc[(file, origin), "sha256"], reveal=receipt(truth),
                            max_field_difference=difference, batch=len(group), batch_seconds=seconds))
                        index = pd.MultiIndex.from_product([list(issued), ["u", "v"], range(1, 201)],
                                                           names=["method", "channel", "lead"])
                        records.append(pd.DataFrame({"mse": e.reshape(-1)}, index=index).reset_index()
                                       .assign(role=role, file=file, origin=origin, stage=stage, stride=stride))
            print(role, stage, stride, len(ticket), "replayed", flush=True)
    pd.DataFrame(tickets).to_csv(OUT / "rollout-receipts.csv", index=False)
    frame = pd.concat(records, ignore_index=True)
    frame.to_csv(OUT / "rollout-leads.csv.gz", index=False, float_format="%.12g")
    grouped = frame.groupby(["role", "stage", "stride", "method", "file"]).mse.mean().reset_index()
    totals = grouped.groupby(["role", "stage", "stride", "method"]).mse.mean().unstack()
    totals["gain_vs_raw"] = 100 * (1 - totals.feedback / totals.raw)
    totals.to_csv(OUT / "rollout-scores.csv")
    print(totals.to_string())


if __name__ == "__main__":
    main()
