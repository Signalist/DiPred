"""Issue the fine-resolution diagnostic from a single frozen DiPred trajectory."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from condition_issue import load_tangents
from condition_readout import ready, support_fields
from dynamic_action import directions
from issue_sign import Issue
from lead_resolution import LOCK, OUT, ROOT, STEPS, forecast, inputs
from matched_modality import paths, validate
from ridge_data import FOLDS, fold_arrays
from scale_screen import feature_views, frozen_center, restore
from train_prefix import configure


class LeadIssuer(Issue):
    def __init__(self, fold):
        super().__init__(fold, "aligned")
        self.folder = OUT / f"fold{fold}_lead_tangent"

    @torch.no_grad()
    def read(self, x, history, strict, native, tangent, rate):
        r = torch.full((len(x),), rate, device=x.device)
        anchor = frozen_center(x, history, strict, strict, r, self.fold, 42, self.history.previous)
        anchor = anchor + restore(42, self.fold, "zero_native", 320)(feature_views(x, history, strict, strict, r)["zero_native"])
        batch = SimpleNamespace(observed=x, upstream=history, strict=strict, native=native, anchor=anchor,
                                rows=[{"rate": rate} for _ in x])
        d = directions(batch, {"aligned": tangent})["aligned"]
        keys = inputs(ready(batch, d, "aligned", support_fields(x, self.history.helper)), d)
        delta, _ = forecast("lead_tangent", STEPS[-1], self.folder, keys, d)
        return (anchor + delta).cpu()


def audit():
    observed, _ = paths()
    validate(observed)
    packet = torch.load(observed, map_location="cpu", weights_only=False)
    derivatives = load_tangents()
    issuer = LeadIssuer(0)
    _, indexes = fold_arrays(packet["rows"], FOLDS[0])
    output = []
    for rate in (1, 2):
        i = next(j for j in indexes if packet["rows"][j]["rate"] == rate)
        q = slice(i, i+1)
        x = packet["x"][q].cuda().contiguous()
        reference = packet["shared"]
        strict = torch.stack([z["strict_full"][q] for z in packet["pred"].values()]).mean(0).cuda()
        h = reference["strong_state_history"][q].cuda()
        b = reference["native"][q].cuda()
        t = derivatives["fields"]["aligned"][q].cuda()
        point = issuer(x, rate)
        error = (point - issuer.read(x, h, strict, b, t, rate)).abs()
        output.append(dict(file=packet["rows"][i]["file"], rate=rate, steps=len(issuer.steps), issue_ms=issuer.latency,
                           rmse=error.square().mean().sqrt().item(), max_abs=error.max().item()))
    table = pd.DataFrame(output)
    assert table.steps.eq(4).all() and table.rmse.lt(8e-5).all()
    record = OUT / "online.csv"
    table.to_csv(record, index=False)
    write(OUT / "online.json", dict(code=sha_file(__file__), lock=sha_file(LOCK), observed=sha_file(observed),
          products={record.name: sha_file(record)}, new_denoises=int(table.steps.sum()), target_reads=0))
    print(table.to_string(index=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("observed", type=Path, nargs="?")
    p.add_argument("predicted", type=Path, nargs="?")
    p.add_argument("--audit", action="store_true")
    p.add_argument("--fold", type=int, choices=range(3), default=0)
    p.add_argument("--rate", type=int, choices=(1, 2), default=2)
    a = p.parse_args()
    configure()
    torch.set_num_threads(4)
    if a.audit:
        audit()
    else:
        if a.observed is None or a.predicted is None:
            p.error("both observed and predicted file paths are required")
        x = torch.as_tensor(np.load(a.observed, allow_pickle=False), device="cuda", dtype=torch.float32)
        assert x.shape == (2,20,32,64)
        np.save(a.predicted, LeadIssuer(a.fold)(x.unsqueeze(0).contiguous(), a.rate)[0].numpy(), allow_pickle=False)


if __name__ == "__main__":
    main()
