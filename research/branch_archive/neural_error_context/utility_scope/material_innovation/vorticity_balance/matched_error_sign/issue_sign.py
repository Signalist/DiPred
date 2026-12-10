"""Issue a held-fold point forecast from one 20-frame observation window."""
import argparse
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from condition_issue import Native, STEPS, conditioned_issue, directions as observed_directions, load_tangents, native_defaults
from dynamic_action import directions
from issue_attention import Forecast as HistoryPath
from kinematics_data import physical
from matched_modality import paths, validate
from overlap_features import MODES
from ridge_data import FOLDS, fold_arrays
from run_innovations import read_json
from scale_screen import feature_views, frozen_center, restore
from screen_sign import INTERVALS, LOCK, OUT, ROOT, apply, sign_readout, support_fields
from train_prefix import configure


class Issue:
    def __init__(self, fold, mode):
        self.history = HistoryPath("zero_native", fold, 42)
        assert self.history.center.issue.native is None
        self.fold, self.mode = fold, mode
        self.native = Native()
        self.steps = []
        self.hook = self.native.net.net.register_forward_pre_hook(lambda _, args: self.steps.append(int(args[1][0])))
        note = OUT / f"fold{fold}_{mode}" / "receipt.json"
        assert read_json(OUT / "receipt.json")["fits"][note.parent.name] == sha_file(note)
        receipt = read_json(note)
        assert receipt["lock"] == sha_file(LOCK)
        self.weight_path = note.parent / f"step{INTERVALS[-1]}.pt"
        self.identity = receipt["products"][self.weight_path.name]

    @torch.no_grad()
    def read(self, x, upstream, strict, b, tangent, rate):
        rate_tensor = torch.full((len(x),), rate, device=x.device)
        h = frozen_center(x, upstream, strict, strict, rate_tensor, self.fold, 42, self.history.previous)
        model = restore(42, self.fold, "zero_native", 320)
        anchor = h + model(feature_views(x, upstream, strict, strict, rate_tensor)["zero_native"])
        batch = SimpleNamespace(observed=x, anchor=anchor, upstream=upstream, strict=strict, native=b,
                                rows=[{"rate": rate} for _ in x])
        background = support_fields(x, self.history.helper)
        d = directions(batch, {"aligned": tangent})["aligned"]
        cues = sign_readout(batch, d, background, helper=self.history.helper)
        dz, _ = apply(cues[self.mode], d, self.weight_path, self.identity)
        return (anchor + dz).cpu()

    @torch.no_grad()
    def __call__(self, x, rate):
        assert x.shape[1:] == (2, 20, 32, 64) and x.isfinite().all() and rate in (1, 2)
        native_defaults()
        torch.cuda.synchronize()
        start = perf_counter()
        u = physical(self.history.center(x)[0])
        p = torch.stack([m(x, rate) for m in self.history.strict]).mean(0)
        assert all(not m.source.spatial.engine.steps for m in self.history.strict)
        self.steps.clear()
        seed = observed_directions(x, self.history.helper)["aligned"]
        b, tangent = conditioned_issue(self.native, x, seed)
        assert self.steps == list(STEPS)
        out = self.read(x, u, p, b, tangent, rate)
        torch.cuda.synchronize()
        self.latency = (perf_counter() - start) * 1000
        return out


@torch.no_grad()
def audit():
    observed, _ = paths()
    validate(observed)
    packet = torch.load(observed, map_location="cpu", weights_only=False)
    tangents = load_tangents()
    assert packet["rows"] == tangents["rows"]
    rows = []
    max_mask_delta = 0.
    for fold, keys in enumerate(FOLDS):
        issuer = Issue(fold, "aligned")
        _, idx = fold_arrays(packet["rows"], keys)
        a = packet["x"][idx].cuda().contiguous()
        b = packet["shared"]["native"][idx].cuda()
        u = packet["shared"]["strong_state_history"][idx].cuda()
        p = torch.stack([r["strict_full"][idx] for r in packet["pred"].values()]).mean(0).cuda()
        rt = torch.tensor([packet["rows"][i]["rate"] for i in idx], device=a.device)
        h = frozen_center(a, u, p, p, rt, fold, 42, issuer.history.previous)
        m = restore(42, fold, "zero_native", 320)
        h = h + m(feature_views(a, u, p, p, rt)["zero_native"])
        grid = SimpleNamespace(observed=a, anchor=h, upstream=u, strict=p, native=b)
        all_d = {k: v[idx].cuda() for k, v in tangents["fields"].items()}
        common = directions(grid, all_d)["aligned"]
        single = directions(grid, {"aligned": all_d["aligned"]})["aligned"]
        max_mask_delta = max(max_mask_delta, (common - single).abs().max().item())
        for rate in (1, 2):
            j = int((rt == rate).nonzero()[0].item())
            s = slice(j, j+1)
            actual = issuer(a[s], rate)
            archived = issuer.read(a[s], u[s], p[s], b[s], all_d["aligned"][s], rate)
            delta = (actual - archived).abs()
            rows.append(dict(file=packet["rows"][idx[j]]["file"], fold=fold, rate=rate,
                             steps=len(issuer.steps), issue_ms=issuer.latency, rmse=delta.square().mean().sqrt().item(),
                             max_abs=delta.max().item()))
    frame = pd.DataFrame(rows)
    assert max_mask_delta == 0 and frame.steps.eq(4).all() and frame.rmse.lt(8e-5).all()
    destination = ROOT / "online.csv"
    frame.to_csv(destination, index=False)
    write(ROOT / "online.json", dict(code=sha_file(Path(__file__)), observed=sha_file(observed), lock=sha_file(LOCK),
          screen=sha_file(OUT / "receipt.json"), table=sha_file(destination), mask_difference=max_mask_delta,
          mask_windows=len(packet["rows"]), new_denoises=int(frame.steps.sum()), target_reads=0))
    print(frame.to_string(index=False), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("observed", type=Path, nargs="?")
    p.add_argument("predicted", type=Path, nargs="?")
    p.add_argument("--fold", type=int, choices=range(3), default=0)
    p.add_argument("--rate", type=int, choices=(1, 2), default=2)
    p.add_argument("--mode", choices=MODES, default="aligned")
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    configure()
    torch.set_num_threads(4)
    if args.audit:
        audit()
        return
    if args.observed is None or args.predicted is None:
        p.error("observation and output paths are required")
    x = torch.as_tensor(np.load(args.observed, allow_pickle=False), device="cuda", dtype=torch.float32)
    assert x.shape == (2, 20, 32, 64)
    out = Issue(args.fold, args.mode)(x.unsqueeze(0).contiguous(), args.rate)
    np.save(args.predicted, out[0].numpy(), allow_pickle=False)


if __name__ == "__main__":
    main()
