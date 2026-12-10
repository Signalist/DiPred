"""Hold initialization and propagation apart on the same fixed strong blend."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from acquire_poitiers import sha_file, write
from boundary_edges import Fold
from data_band import MatchedWindows
from edge_state import expand, predict
from episode_model import coarse
from fit_dictionary import BASIS, COVERAGE, EXPERTS, batches
from fit_edges import BASE, OUT as FIT, evaluation_inputs, load, training_inputs
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pairs import AUX, auxiliary
from frozen_blend import weights
from frozen_reference import FrozenReference, reference_receipts
from hidden_cache import RECORD, HiddenArchive
from physical_fields import KEYS, SCOPES
from physical_scores import fit_scores
from ridge_data import FOLDS
from score_actual_transfer import anchor_parity
from score_components import checked
from score_external import GZIP
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "diagnostic"
PATCH = [4, 13]
TRUE = ("oracle_previous_carry", "oracle_previous_point", "oracle_previous_spatial",
        "oracle_initial_spatial", "oracle_initial_carry")
ARMS = (*TRUE, "legal_initial_spatial", "legal_parallel")


def observations(residual):
    n, c, frames, h, w = residual.shape
    past = residual[:, :, :-1].transpose(1, 2).reshape(n*(frames-1), c, h, w)
    views = F.unfold(F.pad(past, (1, 1, 1, 1), mode="replicate"), kernel_size=3)
    x = views.transpose(1, 2).reshape(n, (frames-1)*h*w, 18).double()
    y = residual[:, :, 1:].permute(0, 2, 3, 4, 1).reshape(n, (frames-1)*h*w, c).double()
    return x, y


def solve(x, y, w, offsets):
    features = x[:, :, offsets]
    size = features.shape[-1]
    w = w[:, None, None]
    sx = (features * w.sqrt()).reshape(-1, size)
    sy = (y * w.sqrt()).reshape(-1, 2)
    gram = sx.mT @ sx
    rhs = sx.mT @ sy
    reg = .001 * gram.diag().mean().clamp_min(1e-10)
    coef = torch.linalg.solve(gram + reg * torch.eye(size, device=x.device, dtype=x.dtype), rhs)
    packed = x.new_zeros((18, 2))
    packed[offsets] = coef
    return packed.mT.reshape(2, 2, 3, 3).float()


def fit_transitions(residual, meta, fold):
    kernels, registry, source = {}, [], []
    for (medium, rate), data in meta.groupby(["medium", "rate"]):
        ids = data.index.to_numpy()
        obs, truth = observations(residual[ids])
        importance = obs.new_tensor(1 / data.groupby("file").file.transform("size").to_numpy())
        functions = {}
        for arm, features in (("point", PATCH), ("spatial", list(range(18)))):
            kernel = solve(obs, truth, importance, features)
            functions[arm] = kernel
            guess = execute(kernel, residual[ids, :, :-1])
            mse = (guess-residual[ids, :, 1:]).square().mean((1, 2, 3, 4)).cpu().numpy()
            source.append(data[KEYS].assign(medium=medium, arm=arm, error=mse))
            for channel, line in enumerate(kernel.cpu().reshape(2, -1).tolist()):
                registry.extend(dict(fold=fold, medium=medium, rate=rate, arm=arm, output=channel,
                                     index=i, weight=w) for i, w in enumerate(line))
        kernels[(medium, rate)] = functions
    return kernels, pd.DataFrame(registry), pd.concat(source, ignore_index=True)


def execute(kernel, x):
    n, channels, length, h, w = x.shape
    flat = x.transpose(1, 2).reshape(n*length, channels, h, w)
    out = F.conv2d(F.pad(flat, (1, 1, 1, 1), mode="replicate"), kernel)
    return out.reshape(n, length, channels, h, w).transpose(1, 2)


def rollout(kernel, first):
    s = [first]
    for _ in range(19):
        s.append(execute(kernel, s[-1]))
    return torch.cat(s, dim=2)


def evaluate(panel, data, model, kernels, meta, fold, raw, energy):
    e = coarse(panel.data["y"] - data.anchor)
    point, delta = predict(model, data, "joint_latent")
    records(raw, panel, fold, BASE, 0, 42, data.anchor.cpu())
    records(raw, panel, fold, "legal_parallel", 1, 42, point.cpu())
    medium = meta.medium.iloc[0]
    result = {k: torch.empty_like(e) for k in ARMS if k != "legal_parallel"}
    for rate, rows in meta.groupby("rate"):
        take = rows.index.to_list()
        previous = e[take, :, :-1]
        first = e[take, :, :1]
        weights = kernels[(medium, rate)]
        for name, field in (
            ("oracle_previous_carry", previous),
            ("oracle_previous_point", execute(weights["point"], previous)),
            ("oracle_previous_spatial", execute(weights["spatial"], previous)),
        ):
            result[name][take] = torch.cat((torch.zeros_like(first), field), dim=2)
        result["oracle_initial_spatial"][take] = rollout(weights["spatial"], first)
        result["oracle_initial_carry"][take] = first.expand(-1, -1, 20, -1, -1)
        result["legal_initial_spatial"][take] = rollout(weights["spatial"], coarse(delta[take, :, :1]))
    for arm, field in result.items():
        assert field.isfinite().all()
        records(raw, panel, fold, arm, 1, 42, (data.anchor + expand(field)).cpu())
        energy.append(meta[KEYS].assign(scope=panel.scope, arm=arm, truth_assisted=arm in TRUE,
                                        energy=field.square().mean((1, 2, 3, 4)).cpu().numpy(),
                                        last_energy=field[:, :, -1].square().mean((1, 2, 3)).cpu().numpy(),
                                        true_coarse_mse=e.square().mean((1, 2, 3, 4)).cpu().numpy(),
                                        true_first_power=e[:, :, 0].square().mean((1, 2, 3)).cpu().numpy()))


@torch.inference_mode()
def run():
    OUT.mkdir(exist_ok=True)
    base = FIT / "42"
    prior_data = checked(base, "physical_leads.csv.gz")
    prior_roster = checked(base, "roster.csv.gz")
    coverage, stats, experts, short = map(verify, (COVERAGE, BASIS, EXPERTS, AUX))
    state, archive, data = reference_receipts(), HiddenArchive(), MatchedWindows()
    weights_of_mix = weights()
    spec = dict(data=data.provenance, native=sha_file(RECORD / "receipt.json"), parent=sha_file(base / "receipt.json"),
                code=sha_file(__file__), protocol=sha_file(ROOT / "PROTOCOL.md"), arms=list(ARMS), future_feedback=False,
                truth_diagnostic=list(TRUE))
    write(OUT / "definition.json", spec)
    raw, operators, source, amplitudes = [], [], [], []
    for fold in range(len(FOLDS)):
        reference = FrozenReference(fold, state[0])
        aux = auxiliary(fold, short)["forward"]
        registered = Fold(fold, data.fold(fold))
        features, target, _, held = batches(registered, archive, fold, coverage, stats, experts)
        _, numerical = reference.replay(features)
        src, meta = training_inputs(registered, fold, archive, features, target, numerical, weights_of_mix, aux)
        proof = prior_roster[prior_roster.fold.eq(fold) & prior_roster.split.eq("source")]
        assert meta.input_sha256.tolist() == proof.input_sha256.tolist()
        kernels, operator, errors = fit_transitions(coarse(target - src.anchor), meta, fold)
        operators.append(operator)
        source.append(errors)
        direct = load(base / str(fold) / "joint_latent", 240)
        for panel, item, p in held:
            if panel.scope not in SCOPES:
                continue
            point = p if panel.scope == SCOPES[0] else reference.replay(item)[1]
            batch, _, rows = evaluation_inputs(panel, item, fold, point, weights_of_mix, archive, aux)
            assert set(rows.input_sha256).isdisjoint(meta.input_sha256)
            evaluate(panel, batch, direct, kernels, rows, fold, raw, amplitudes)
        print(f"Fold {fold}: source-only point/spatial operators and six rollout diagnostics.", flush=True)
    raw = with_columns(pd.DataFrame(raw))
    anchor_parity(raw, prior_data, BASE, BASE)
    anchor_parity(raw, prior_data[prior_data.checkpoint.eq(240)], "legal_parallel", "joint_latent")
    raw.to_csv(OUT / "physical_leads.csv.gz", index=False, compression=GZIP)
    table = fit_scores(raw, [(a, BASE) for a in ARMS] + [
        ("oracle_previous_spatial", "oracle_previous_carry"),
        ("oracle_previous_spatial", "oracle_previous_point"),
        ("oracle_initial_spatial", "oracle_initial_carry"),
        ("legal_initial_spatial", "legal_parallel"),
    ], (1,))
    table.to_csv(OUT / "paired.csv", index=False)
    later = raw[raw.lead.gt(1)].groupby(["scope", "arm", "file"]).mse.mean().groupby(level=[0, 1]).mean()
    whole = raw.groupby(["scope", "arm", "file"]).mse.mean().groupby(level=[0, 1]).mean()
    example = pd.DataFrame(dict(mse_2_20=later, mse_1_20=whole)).reset_index()
    for metric in ("mse_2_20", "mse_1_20"):
        example[f"{metric}_gain_pct"] = 100 * (
            1 - example[metric] / example.scope.map(example[example.arm.eq(BASE)].set_index("scope")[metric]))
    example.to_csv(OUT / "rollout_summary.csv", index=False)
    for name, values in (("source_mse", source), ("operators", operators), ("rollout_energy", amplitudes)):
        pd.concat(values, ignore_index=True).to_csv(OUT / f"{name}.csv", index=False)
    save_receipt(OUT, "receipt.json", design=sha_file(OUT / "definition.json"), new_native_denoises=0,
                 new_confirmation_opened=0, held_windows_each=64)
    print(example.round(7).to_string(index=False), flush=True)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
