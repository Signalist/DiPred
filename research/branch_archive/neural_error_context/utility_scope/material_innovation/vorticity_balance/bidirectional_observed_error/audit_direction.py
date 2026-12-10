"""Separate signed direction, magnitude, and clock-aligned opportunity offline."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file
from data_band import MatchedWindows
from fit_dictionary import BASIS, COVERAGE, EXPERTS, batches
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pair_correction import OUT as FITS, ROOT, load
from fit_pairs import AUX, auxiliary
from fit_predictor_span import project
from hidden_cache import HiddenArchive
from intersection import field, patches
from pair_model import predict, prepare
from physical_scores import fit_scores
from ridge_data import FOLDS
from score_actual_transfer import anchor_parity
from score_components import checked
from score_external import GZIP
from score_supervised import later_only
from train_prefix import configure

OUT = ROOT / "attribution"
MODELS = ("paired_error", "direct", "forward_error")
VALUES = ("whole", "dynamic", "span_free")


def directional_ratio(residual, direction, dim, nonnegative=True):
    alignment = (residual*direction).sum(dim, keepdim=True)
    length = direction.square().sum(dim, keepdim=True)
    factor = torch.where(length > 1e-12, alignment/length.clamp_min(1e-12), 0)
    return factor.clamp_min(0) if nonnegative else factor


def time_derivative(point):
    # Measure leadwise velocity change, with a one-sided derivative at each endpoint.
    left = point[:, :, torch.arange(point.shape[2], device=point.device).sub(1).clamp_min(0)]
    right = point[:, :, torch.arange(point.shape[2], device=point.device).add(1).clamp_max(point.shape[2]-1)]
    distance = point.new_full((point.shape[2],), 2.)
    distance[0] = distance[-1] = 1
    return (right-left)/distance[None, None, :, None, None]


@torch.no_grad()
def clock_oracle(residual, direction, maximum=None):
    r, d = patches(residual).double(), patches(direction).double()
    fraction = directional_ratio(r, d, -1, nonnegative=False)
    if maximum is not None:
        fraction = fraction.clamp(-maximum, maximum)
    return field(d*fraction, residual)


@torch.no_grad()
def characterize(item, p, target, outputs):
    d = item.base.fine.data
    first, second = d.direction, d.native-d.centers[:, 1]
    rhs = target-p
    point, table = {}, {}
    for name, delta in outputs.items():
        mean = delta.mean(2, keepdim=True).expand_as(delta)
        dynamic = delta-mean
        outside = project(delta, first, second)
        inside = delta-outside
        torch.testing.assert_close(inside+outside, delta, rtol=3e-5, atol=2e-8)
        parts = dict(whole=delta, mean=mean, dynamic=dynamic, span_free=outside, span=inside)
        for tag, update in parts.items():
            k = f"{name}_{tag}"
            point[k] = p+update
            for region, frame in (("full", slice(None)), ("first", slice(0, 1)),
                                  ("later", slice(1, None))):
                r = rhs[:, :, frame].double()
                u = update[:, :, frame].double()
                inner = (r*u).mean((1, 2, 3, 4))
                base = r.square().mean((1, 2, 3, 4))
                energy = u.square().mean((1, 2, 3, 4))
                cosine = inner/(base*energy).clamp_min(1e-24).sqrt()
                table[k, region] = torch.stack((base, 2*inner, energy, cosine), dim=1)
            if tag in VALUES:
                # Truth is used solely to choose scalar multipliers of a frozen learned direction.
                scale = directional_ratio(rhs.double(), update.double(), (1, 2, 3, 4))
                lead = directional_ratio(rhs.double(), update.double(), (1, 3, 4))
                point[k+"_oracle_window"] = p+(update*scale).float()
                point[k+"_oracle_lead"] = p+(update*lead).float()
    amp = outputs["direct"].double().square().mean((1, 3, 4), keepdim=True).sqrt()
    for name, delta in outputs.items():
        scale = delta.double().square().mean((1, 3, 4), keepdim=True).sqrt()
        update = torch.where(scale > 1e-10, delta*amp/scale.clamp_min(1e-10), 0)
        point[f"{name}_energy_matched"] = p+update.float()
    velocity = time_derivative(p)
    phase = project(velocity, first, second)
    for name, f in (("clock_direction", velocity), ("outside_span_clock_direction", phase)):
        for maximum in (None, .5):
            tag = "_oracle" if maximum is None else "_half_step_oracle"
            point[name+tag] = p+clock_oracle(rhs, f, maximum)
    return point, table


def run():
    bank, cache = MatchedWindows(), HiddenArchive()
    coverage, basis, experts, aux = map(verify, (COVERAGE, BASIS, EXPERTS, AUX))
    sources = FITS / "42"
    previous = verify(sources)
    OUT.mkdir(exist_ok=True)
    raw, spectra = [], []
    for fold in range(len(FOLDS)):
        _, _, _, panels = batches(bank, cache, fold, coverage, basis, experts)
        tools = auxiliary(fold, aux)
        nets = {}
        for name in MODELS:
            path = sources / str(fold) / name
            assert sha_file(path / "receipt.json") == previous["fits"][f"{fold}/{name}"]
            nets[name] = load(path, 480)
        for panel, item, p in panels:
            packet = prepare(item, p, panel.data["x"], tools)
            actions = {name: predict(net, packet, name)[1] for name, net in nets.items()}
            outputs, factors = characterize(item, p, panel.data["y"], actions)
            records(raw, panel, fold, "issued_experts", 0, 42, p.cpu())
            for name, point in outputs.items():
                records(raw, panel, fold, name, 0, 42, point.cpu())
            columns = ["mse_reference", "twice_alignment", "energy", "cosine"]
            for (arm, scope), fields in factors.items():
                meta = panel.data["rows"][["group", "file", "rate", "boundary"]].copy()
                meta[columns] = fields.cpu().numpy()
                spectra.append(meta.assign(scope=panel.scope, fold=fold, arm=arm, region=scope))
        print(f"fold {fold} phase and direction diagnostics complete", flush=True)
    values = with_columns(pd.DataFrame(raw))
    saved = checked(sources, "physical_leads.csv.gz").query("checkpoint==480 or arm=='issued_experts'")
    anchor_parity(values, saved, "issued_experts", "issued_experts")
    for name in MODELS:
        anchor_parity(values, saved, name+"_whole", name)
    values.to_csv(OUT / "physical_leads.csv.gz", index=False, compression=GZIP)
    pd.concat(spectra, ignore_index=True).to_csv(OUT / "alignment.csv.gz", index=False, compression=GZIP)
    pairs = [(k, "issued_experts") for k in set(values.arm) if k != "issued_experts"]
    pairs.sort()
    late = later_only(values, pairs).query("checkpoint==480").assign(checkpoint=0)
    score = pd.concat((fit_scores(values, pairs, [0]), late), ignore_index=True)
    score.to_csv(OUT / "paired.csv", index=False)
    save_receipt(OUT, "receipt.json", code=sha_file(Path(__file__)), fit=sha_file(sources / "receipt.json"),
                 truth_assisted="all arms whose name ends in oracle, oracle_window, or oracle_lead",
                 new_native_denoises=0, new_confirmation_opened=0)
    print(score.query("view=='full' and rate==0 and metric=='mse' and scope=='measured_original'")[
        ["arm", "effect_pct", "group_lo", "group_hi"]].round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
