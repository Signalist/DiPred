"""Separate residual transfer across clocks from a change of the projection direction."""

import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from data_band import MatchedWindows
from expert_risk import cells, context
from fit_episode import strategy
from fit_horizon_state import save_receipt
from fit_joint_risk import ROOT, NATIVE_FITS, HISTORY_FITS, by_rate, forecasts, geometry_source
from fit_pair_state import load
from hidden_cache import HiddenArchive, RECORD, tensor_keys
from paired_windows import paired_indices
from ridge_data import FOLDS
from score_external import GZIP
from train_prefix import configure

OUT = ROOT / "shared_direction"


def cosine(a, b, center):
    if center:
        a, b = (x - x.mean(dim=-1, keepdim=True) for x in (a, b))
    vol = (a.square().mean(-1) * b.square().mean(-1)).clamp_min(1e-18).sqrt()
    return (a * b).mean(-1) / vol


def inspect(meta, r, d, target, fold, scope):
    near, far = paired_indices(meta)
    assert torch.equal(target[near, :, 1::2], target[far, :, :10])
    x, y = r[near, :, 1::2].double(), r[far, :, :10].double()
    a, b = d[near, :, 1::2].double(), d[far, :, :10].double()
    shared = .5 * (a + b)
    control = shared.roll(16, dims=-1)
    names = {
        "actual_common_residual": (x.transpose(1, 2).flatten(2), y.transpose(1, 2).flatten(2)),
        "actual_disagreement_direction": (a.transpose(1, 2).flatten(2), b.transpose(1, 2).flatten(2)),
        "own_alignment": (cells(x * a).flatten(3)[:, 0], cells(y * b).flatten(3)[:, 0]),
        "same_alignment": (cells(x * shared).flatten(3)[:, 0], cells(y * shared).flatten(3)[:, 0]),
        "same_shifted_alignment": (cells(x * control).flatten(3)[:, 0], cells(y * control).flatten(3)[:, 0])
    }
    ids = meta.iloc[near][["group", "file", "boundary"]].to_dict("records")
    rows = []
    for title, (a, b) in names.items():
        stats = torch.stack((cosine(a,b,False), cosine(a,b,True)), dim=-1).cpu().tolist()
        rows.extend(dict(**q, fold=fold, scope=scope, lead=j, seconds=.04*j, term=title,
                         cosine=q1, centered_cosine=q2)
                    for q, stats0 in zip(ids, stats) for j, (q1,q2) in enumerate(stats0, 1))
    return rows


def run():
    bank, archive = MatchedWindows(), HiddenArchive()
    OUT.mkdir(exist_ok=True, parents=True)
    fit = ROOT / "fits/42_960/receipt.json"
    definition = OUT / "definition.json"
    write(definition, dict(code=sha_file(__file__), source=bank.provenance, native=sha_file(RECORD / "receipt.json"),
                           frozen_predictions=sha_file(fit), future_used_for="isolated score only"))
    rows = []
    for f in range(len(FOLDS)):
        a, _, targets, matching, _, cutoff, *_ = bank.fold(f)
        base, proxy = strategy("measured", f, 42, cutoff)
        models = [load(p / str(f) / "pair_mse", 960) for p in (NATIVE_FITS, HISTORY_FITS)]
        source, _, _, prior, inv, ids = geometry_source(f, models, archive, base, proxy, a, matching)
        seen = set(tensor_keys(a.data["x"][ids]))
        for p in targets:
            assert seen.isdisjoint(tensor_keys(p.data["x"]))
            meta = p.data["rows"]
            z, m, d = forecasts(p, slice(None), archive, base, proxy, models)
            x = context(z, m, d, by_rate(meta, inv), by_rate(meta, prior))
            y = p.data["y"]
            rows.extend(inspect(meta, y - x.anchor, d, y, f, p.scope))
        print(f"Fold {f}: shared residual and projection audit complete.", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "clock_pairs.csv.gz", index=False, compression=GZIP)
    s = table.groupby(["scope", "lead", "term", "file"])[["cosine", "centered_cosine"]].mean().groupby(
        level=[0, 1, 2]).mean()
    s.to_csv(OUT / "lead_summary.csv")
    s.groupby(level=[0, 2]).mean().to_csv(OUT / "window_summary.csv")
    save_receipt(OUT, "receipt.json", definition=sha_file(definition), updates=0, new_native_denoises=0,
                 new_confirmation_opened=0)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
