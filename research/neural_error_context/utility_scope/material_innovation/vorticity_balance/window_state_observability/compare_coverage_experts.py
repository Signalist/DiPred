"""Compare independently trained coverage experts on the same held windows."""

from pathlib import Path

import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from fit_larger_sources import OUT as ENDPOINT
from fit_operator import predict, restore
from fit_signed_state import inputs, readouts
from fit_temporal_coverage import OUT as TEMPORAL
from probe_repeatability import PANEL_NAMES, load_panels
from regime_data import CENTER, HISTORY
from ridge_data import FOLDS, fold_arrays
from run_innovations import read_json
from score_components import checked
from score_external import GZIP
from score_orthogonal_confidence import comparisons
from score_views import save

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "coverage_ensemble"
SEEDS = (42, 7, 109)
CANDIDATES = ("ensemble_signed", "ensemble_blank", "mean_end_middle_signed", "mean_end_middle_blank")
VARIABLES = ("truth_only_signed_hull", "truth_only_blank_hull")


def three_way_oracle(centers, truth):
    """Best convex weights for the three arms, including all degenerate edges."""
    endpoints = [f.to(torch.float64) for f in centers]
    origin, y, z = endpoints
    error = truth.to(torch.float64) - origin
    vectors = (y - origin, z - origin)
    flat = torch.stack(vectors, dim=1).flatten(2)
    n = flat.shape[-1]
    gram = (flat @ flat.transpose(-1, -2)) / n
    rhs = (flat @ error.flatten(1).unsqueeze(2)) / n
    full = torch.linalg.solve(gram + 1e-15 * torch.eye(2, dtype=gram.dtype, device=gram.device), rhs).squeeze(-1)
    full = torch.where((full.min(1).values >= 0).unsqueeze(1) & (full.sum(1) <= 1).unsqueeze(1), full, 0.)
    coefficients = [full]
    for a, b in ((0, 1), (0, 2), (1, 2)):
        step = (endpoints[b] - endpoints[a]).flatten(1)
        d = (truth.to(step) - endpoints[a]).flatten(1)
        gain = ((step * d).sum(1) / step.square().sum(1).clamp_min(1e-15)).clamp(0, 1)
        coeff = gain.new_zeros(len(gain), 3)
        coeff[:, a], coeff[:, b] = 1 - gain, gain
        coefficients.append(coeff[:, 1:])
    gains = torch.stack(coefficients, dim=1)
    hypotheses = (torch.stack(vectors, dim=1).unsqueeze(1) *
                  gains.view(len(y), len(coefficients), 2, 1, 1, 1, 1)).sum(2) + origin.unsqueeze(1)
    losses = (hypotheses - truth.unsqueeze(1)).square().flatten(2).mean(2)
    chosen = losses.argmin(1)
    index = torch.arange(len(chosen), device=chosen.device)
    forecast = hypotheses[index, chosen].to(truth.dtype)
    weight = gains[index, chosen]
    weight = torch.cat((1 - weight.sum(1, keepdim=True), weight), dim=1)
    vertex_risk = (torch.stack(endpoints, 1) - truth.unsqueeze(1)).square().flatten(2).mean(2).min(1).values
    assert (losses[index, chosen] <= vertex_risk + 1e-12).all()
    return forecast, weight


def source_model(dir_, fold, arm, step):
    tag = f"{fold}/{arm}"
    note = read_json(dir_ / "receipt.json")
    p = dir_ / tag
    assert sha_file(p / "receipt.json") == note["fits"][tag]
    return restore(p, step, False)


@torch.inference_mode()
def run():
    panels, encoded, data = load_panels()
    OUT.mkdir(parents=True, exist_ok=True)
    raw, oracle, coefficients, receipts = [], [], [], {}
    for seed in SEEDS:
        times, end = TEMPORAL / str(seed), ENDPOINT / str(seed)
        receipts[str(seed)] = dict(temporal=sha_file(times / "receipt.json"), endpoint=sha_file(end / "receipt.json"))
        for fold, held in enumerate(FOLDS):
            for kind in ("signed", "blank"):
                mode = "solve_aligned" if kind == "signed" else "solve_blank"
                inputs_expected = ((end, f"expanded_{kind}"), (times, f"middle_{kind}"), (times, f"mixed_{kind}"))
                models = [source_model(p, fold, name, 480) for p, name in inputs_expected]
                for scope, panel, bundle in zip(PANEL_NAMES, panels, encoded):
                    _, ids = fold_arrays(panel["rows"].to_dict("records"), held)
                    m = inputs(panel, ids)
                    members = [predict(model, bundle, ids, mode) for model in models]
                    derived = {f"ensemble_{kind}": torch.stack(members).mean(0),
                               f"mean_end_middle_{kind}": (members[0] + members[1]) / 2}
                    for arm, fields in derived.items():
                        raw.extend(dict(row, scope=scope) for row in readouts(m, fields, arm, 480, seed, "numerical", fold))
                    a, weight = three_way_oracle(members, m.target)
                    tag = f"truth_only_{kind}_hull"
                    oracle.extend(dict(r, scope=scope) for r in readouts(m, a, tag, 480, seed, "numerical", fold))
                    roster = panel["rows"].iloc[ids][["file", "boundary", "group", "rate"]]
                    coefficients.append(roster.assign(scope=scope, fold=fold, arm=tag, seed=seed,
                                                      end=weight[:, 0].numpy(), middle=weight[:, 1].numpy(),
                                                      mixed=weight[:, 2].numpy()))
            print(seed, fold, "shared Native cache scored", flush=True)
    reference = pd.concat([checked(TEMPORAL / str(seed), "physical_leads.csv.gz") for seed in SEEDS], ignore_index=True)

    def with_time(records):
        raw = pd.DataFrame(records)
        return raw.assign(first=raw.mse.where(raw.lead.eq(1)), early5=raw.mse.where(raw.lead.le(5)),
                          late5=raw.mse.where(raw.lead.ge(16)))

    legitimate = with_time(raw)
    future_only = with_time(oracle)
    truth_only_pairs = [(a, b) for a in VARIABLES for b in ("mixed_signed", "mixed_blank",
                         "ensemble_signed", "ensemble_blank", "source_history", CENTER)]
    endpoints = ("expanded_blank", "expanded_signed", "middle_signed", "mixed_signed", "mixed_blank",
                 "source_history", CENTER, HISTORY, "native")
    actual = save(OUT / "score", pd.concat([reference, legitimate], ignore_index=True),
                  [(a, b) for a in CANDIDATES for b in endpoints],
                  {"native": "Native DiPred", CENTER: "Released strongest forecast", "source_history": "Strong source history",
                   "expanded_signed": "Endpoint only", "middle_signed": "Middle only", "mixed_signed": "Mixed origins",
                   "ensemble_signed": "Three coverage experts", "ensemble_blank": "Three experts, masked"},
                  dict(kind="physical", fits=receipts, code=sha_file(__file__)))
    diagnosis = comparisons(pd.concat([reference, legitimate, future_only], ignore_index=True), truth_only_pairs)
    products = {
        "physical_leads.csv.gz": legitimate, "truth_only_leads.csv.gz": future_only,
        "truth_only_weights.csv": pd.concat(coefficients, ignore_index=True), "truth_only_pairs.csv": diagnosis
    }
    for name, table in products.items():
        table.to_csv(OUT / name, index=False, compression=GZIP if name.endswith(".gz") else None)
    write(OUT / "receipt.json", dict(code=sha_file(__file__), protocol=sha_file(ROOT / "COVERAGE_ENSEMBLE_PROTOCOL.md"),
          data=data, fits=receipts, legitimate_deployment_uses_target=False, new_native_denoises=0, new_training_updates=0,
          new_confirmation_opened=0, products={name: sha_file(OUT / name) for name in products}))
    columns = ["scope", "arm", "reference", "effect_pct", "file_lo", "file_hi"]
    print(actual.query("checkpoint==480 & rate==0 & view=='full' & metric=='mse' & arm=='ensemble_signed'")[columns]
          .round(5).to_string(index=False), flush=True)
    print(diagnosis.query("checkpoint==480 & rate==0 & view=='full' & metric=='mse' & reference=='source_history'")[columns]
          .round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
