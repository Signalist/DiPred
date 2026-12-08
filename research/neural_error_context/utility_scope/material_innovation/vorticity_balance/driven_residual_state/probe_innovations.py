"""Separate signed innovation learnability from full residual learnability."""

from fit_driven import OUT as FIT, ROOT, restore

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from boundary_edges import Fold
from data_band import MatchedWindows
from driven_state import predict
from edge_state import align_norm, expand, trailing
from episode_model import UNIT, coarse
from fit_dictionary import BASIS, COVERAGE, EXPERTS, batches
from fit_edges import BASE, evaluation_inputs, training_inputs
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pairs import AUX, auxiliary
from frozen_blend import weights
from frozen_reference import FrozenReference, reference_receipts
from hidden_cache import HiddenArchive
from physical_fields import KEYS, SCOPES
from physical_scores import fit_scores
from probe_transition import OUT as OPERATORS, execute
from ridge_data import FOLDS
from score_actual_transfer import anchor_parity
from score_components import checked
from score_external import GZIP
from train_prefix import configure

OUT = ROOT / "innovation_probe"
ARMS = ("native_signed", "observed_signed", "native_motion")


def features(data, ids, arm):
    full = data.query[ids]
    native = full[:, 8:10]
    if arm == "observed_signed":
        amplitude = native.sinh().norm(dim=1, keepdim=True)
        native = align_norm(full[:, 12:14].sinh(), amplitude).asinh()
        torch.testing.assert_close(native.sinh().norm(dim=1, keepdim=True), amplitude, rtol=3e-6, atol=2e-7)
    support_field = data.support_motion if arm == "native_motion" else data.support_error
    support = support_field[ids].flatten(1, 2).unsqueeze(2).expand(-1, -1, 20, -1, -1)
    common = torch.cat((full[:, :8], full[:, 10:]), dim=1)
    query = torch.cat((common, native, support), dim=1)
    old = trailing(query[:, :18], 1)
    current = query[:, :18]
    clock = full[:, -2:-1]
    inputs = torch.cat((query, current-old, query[:, 6:10]*clock, torch.ones_like(clock)), dim=1)
    return inputs[:, :, 1:]


def design(q, y):
    n, c, t, h, w = q.shape
    x = q.permute(0, 2, 3, 4, 1).reshape(n, t*h*w, c).double()
    e = y.permute(0, 2, 3, 4, 1).reshape(n, t*h*w, 2).double()
    return x, e


def fit(q, y, meta):
    x, e = design(q, y)
    w = x.new_tensor(1 / meta.groupby("file").file.transform("size").to_numpy())[:, None, None].sqrt()
    x, y = (a*b for a, b in ((x, w), (e, w)))
    matrix = x.flatten(0, 1)
    gram = matrix.mT @ matrix
    reg = .002 * gram.diag().mean()
    coef = torch.linalg.solve(gram + reg * torch.eye(gram.size(0), device=gram.device, dtype=gram.dtype),
                              matrix.mT @ y.flatten(0, 1))
    return coef.to(q)


def apply(q, coefficient):
    return torch.einsum("ncthw,ce->nethw", q, coefficient)


def statistics(rows, actual, estimated, split, arm, target):
    dims = (1, 2, 3, 4)
    error = (actual-estimated).square().mean(dims)
    return rows[KEYS].assign(medium=rows.medium.to_numpy(), split=split, arm=arm, target=target,
                             mse=error.cpu().numpy(), power=actual.square().mean(dims).cpu().numpy(),
                             twice_alignment=(2*actual*estimated).mean(dims).cpu().numpy(),
                             energy=estimated.square().mean(dims).cpu().numpy())


def truth_target(kernel, error, aim):
    e = error[:, :, 1:]
    return e if aim == "residual" else e-execute(kernel, error[:, :, :-1])


def recursive(kernel, seed, innovation):
    states = [seed]
    for d in innovation.unbind(2):
        states.append(execute(kernel, states[-1])+d.unsqueeze(2))
    return torch.cat(states, dim=2)


@torch.inference_mode()
def run():
    OUT.mkdir(exist_ok=True)
    cfg = tuple(map(verify, (COVERAGE, BASIS, EXPERTS, AUX)))
    blend = weights()
    group, _ = reference_receipts()
    old = FIT / "42_240"
    previous = checked(old, "physical_leads.csv.gz")
    k = checked(OPERATORS, "operators.csv").query('arm=="spatial"').sort_values(["output", "index"])
    operators = {key: torch.as_tensor(tab.weight.to_numpy(), dtype=torch.float32, device="cuda").view(2, 2, 3, 3)
                 for key, tab in k.groupby(["fold", "medium", "rate"])}
    bank, archive = MatchedWindows(), HiddenArchive()
    design = dict(code=sha_file(__file__), protocol=sha_file(ROOT/"INNOVATION_PROTOCOL.md"),
                  data=bank.provenance, transition=sha_file(OPERATORS/"receipt.json"),
                  initialization=sha_file(old/"receipt.json"), arms=list(ARMS), new_confirmation_opened=0)
    write(OUT/"definition.json", design)
    predictive, summary, fitting = [], [], []
    for fold in range(len(FOLDS)):
        dataset = Fold(fold, bank.fold(fold))
        item, target, _, held = batches(dataset, archive, fold, *cfg[:3])
        frozen = FrozenReference(fold, group)
        _, cf = frozen.replay(item)
        auxiliary_net = auxiliary(fold, cfg[3])["forward"]
        src, train_rows = training_inputs(dataset, fold, archive, item, target, cf, blend, auxiliary_net)
        residual = coarse(target-src.anchor)
        coeff = {}
        for (medium, rate), rows in train_rows.groupby(["medium", "rate"]):
            ids = rows.index.tolist()
            kernel = operators[(fold, medium, rate)]
            for aim in ("innovation", "residual"):
                labels = truth_target(kernel, residual[ids], aim)
                for arm in ARMS:
                    x = features(src, ids, arm)
                    model = fit(x, labels, rows)
                    p = apply(x, model)
                    coeff[(medium, rate, aim, arm)] = model
                    summary.append(statistics(rows, labels, p, "source", arm, aim))
                    values = pd.DataFrame(model.cpu().numpy(), columns=["u", "v"])
                    fitting.append(values.assign(feature=values.index, fold=fold, medium=medium, rate=rate, arm=arm, target=aim))
        initial = restore(old/str(fold)/"driven_recurrent", 240)
        for panel, entry, expert in held:
            if panel.scope not in SCOPES:
                continue
            p = expert if panel.scope == SCOPES[0] else frozen.replay(entry)[1]
            legal, _, meta = evaluation_inputs(panel, entry, fold, p, blend, archive, auxiliary_net)
            assert set(meta.input_sha256).isdisjoint(train_rows.input_sha256)
            e = coarse(panel.data["y"]-legal.anchor)
            issued, increment = predict(initial, legal, "driven_recurrent")
            first = coarse(increment[:, :, :1])
            records(predictive, panel, fold, BASE, 0, 42, legal.anchor.cpu())
            records(predictive, panel, fold, "driven_recurrent", 0, 42, issued.cpu())
            methods = [(aim, arm) for aim in ("innovation", "residual") for arm in ARMS]
            result = {f"{a}_{mode}": torch.empty_like(e) for mode, a in methods}
            for rate, rows in meta.groupby("rate"):
                ids = rows.index.tolist()
                medium = rows.medium.iloc[0]
                kernel = operators[(fold, medium, rate)]
                for aim, arm in methods:
                    x = features(legal, ids, arm)
                    guess = apply(x, coeff[(medium, rate, aim, arm)])
                    truth = truth_target(kernel, e[ids], aim)
                    summary.append(statistics(rows, truth, guess, "held", arm, aim))
                    result[f"{arm}_{aim}"][ids] = (recursive(kernel, first[ids], guess) if aim == "innovation" else
                                                  torch.cat((first[ids], guess), dim=2))
                    if aim == "innovation":
                        aligned = execute(kernel, e[ids, :, :-1])+guess
                        summary.append(statistics(rows, e[ids, :, 1:], aligned,
                                                  "held_oracle_previous", arm, "residual"))
            for name, state in result.items():
                assert state.isfinite().all()
                records(predictive, panel, fold, name, 1, 42, (legal.anchor+expand(state)).cpu())
        print(f"Fold {fold}: matched legal probes for innovations and residual levels.", flush=True)
    values = with_columns(pd.DataFrame(predictive))
    anchor_parity(values, previous, BASE, BASE)
    anchor_parity(values, previous[previous.checkpoint.eq(240)], "driven_recurrent", "driven_recurrent")
    tests = [(f"{mode}_{aim}", BASE) for aim in ("innovation", "residual") for mode in ARMS]
    tests += [(f"{ARMS[0]}_{aim}", f"{r}_{aim}") for aim in ("innovation", "residual") for r in ARMS[1:]]
    table = fit_scores(values, tests, (1,))
    table.to_csv(OUT/"paired.csv", index=False)
    values.to_csv(OUT/"physical_leads.csv.gz", index=False, compression=GZIP)
    trace = pd.concat(summary, ignore_index=True)
    trace.to_csv(OUT/"moment_windows.csv.gz", index=False, compression=GZIP)
    keys = ["medium", "split", "arm", "target", "rate"]
    cols = ["mse", "power", "twice_alignment", "energy"]
    numbers = trace.groupby([*keys, "file"])[cols].mean().groupby(level=keys).mean().reset_index()
    numbers["gain_pct"] = 100*(1-numbers.mse/numbers.power)
    numbers["cosine"] = numbers.twice_alignment/(2*np.sqrt(numbers.power*numbers.energy))
    numbers.to_csv(OUT/"signed_moments.csv", index=False)
    pd.concat(fitting, ignore_index=True).to_csv(OUT/"coefficients.csv.gz", index=False, compression=GZIP)
    save_receipt(OUT,"receipt.json",definition=sha_file(OUT/"definition.json"),
                 new_native_denoises=0,new_confirmation_opened=0,oracle_scored_separately=True)
    print(numbers.query('split=="held"')[["medium", "target", "arm", "rate", "gain_pct", "cosine"]]
          .round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
