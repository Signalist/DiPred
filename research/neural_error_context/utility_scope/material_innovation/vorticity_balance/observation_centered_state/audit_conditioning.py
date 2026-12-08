"""Audit the fitted objective and numerical least-squares limit of the physical rollout."""

from fit_driven import BASE, OUT as DRIVEN, evaluation_inputs, restore, training_inputs

from pathlib import Path

import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from boundary_edges import Fold
from data_band import MatchedWindows
from driven_state import predict
from edge_state import expand
from episode_model import coarse
from fit_age_probe import check_pair, source_observation
from fit_centered import CENTERED, OUT as CENTERED_FIT, read_models, score_source
from fit_common_coordinate import METHODS, OUT as PRIOR, NormalEquations, accumulate, feature_field, phases
from fit_dictionary import BASIS, COVERAGE, EXPERTS, batches
from fit_edges import OUT as EDGE
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pairs import AUX, auxiliary
from frozen_blend import weights
from frozen_reference import FrozenReference, reference_receipts
from hidden_cache import RECORD, HiddenArchive
from physical_fields import SCOPES
from physical_scores import fit_scores
from probe_innovations import apply, recursive
from probe_transition import execute
from ridge_data import FOLDS
from score_actual_transfer import anchor_parity
from score_components import checked
from score_external import GZIP
from support_age import compute
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "conditioning"
PHYSICAL = "rollout_physical"
RIDGE = {"absolute": PHYSICAL, "centered": CENTERED[PHYSICAL]}
ARMS = tuple(f"{method}_{solution}" for method in RIDGE for solution in ("ridge", "least_squares"))
THRESHOLD = 1e-10


class RiskEquations(NormalEquations):
    def __init__(self, example):
        super().__init__(example)
        self.power = self.gram.new_zeros(())
        self.mass = self.gram.new_zeros(())

    def add(self, weights_, features, target):
        super().add(weights_, features, target)
        w = weights_.double().square()
        self.power += (target.double().square().sum(1) * w).sum()
        self.mass += w.sum() * target.size(1)

    def evaluate(self, solution):
        vector = solution.double().flatten()
        value = self.power - 2 * (vector @ self.rhs) + vector @ self.gram @ vector
        return value / self.mass

    def least_squares(self):
        # torch.linalg.eigh expects an explicitly symmetric Gram matrix.
        spectrum, directions = torch.linalg.eigh((self.gram + self.gram.mT) / 2)
        keep = spectrum > spectrum[-1] * THRESHOLD
        span = directions[:, keep]
        vector = span @ ((span.mT @ self.rhs) / spectrum[keep])
        return vector.reshape(-1, 2), spectrum[keep]


class Skip:
    def add(self, weights_, features, target):
        pass


def archived_centered(table, fold, medium, example):
    rows = table[table.fold.eq(fold) & table.medium.eq(medium) & table.kind.eq(RIDGE["centered"])]
    rows = rows.sort_values("index")
    assert rows["index"].tolist() == list(range(2 * example.size(1)))
    return example.new_tensor(rows.weight.to_numpy()).reshape(-1, 2)


def fit(data, y, initial, support, meta, origin, absolute, centered, fold):
    kernels, by_medium, diagnostics, coefficients = {}, {}, [], []
    for medium, whole in meta.groupby("medium"):
        example = feature_field(data, whole.index[:1].tolist(), support, "signed", slice(None))
        k, old = read_models(absolute, fold, medium, example, example.size(1))
        kernels[medium] = k
        stored = {"absolute": old[PHYSICAL], "centered": archived_centered(centered, fold, medium, example)}
        item_weight = (1 / whole.groupby("file").file.transform("size")).to_dict()
        solutions = {}
        for coordinate in RIDGE:
            problem = RiskEquations(example)
            problems = {name: problem if name == PHYSICAL else Skip() for name in METHODS}
            cells = []
            for rate, rows in whole.groupby("rate"):
                ids = rows.index.tolist()
                w = example.new_tensor([item_weight[i] for i in ids]).sqrt()
                offset = origin[ids] if coordinate == "centered" else 0
                for phase in phases(rate):
                    q = feature_field(data, ids, support, "signed", phase)
                    base = data.anchor[ids][:, :, phase] - offset
                    target = y[ids][:, :, phase] - offset
                    seed = initial[ids][:, :, phase][:, :, :1]
                    accumulate(problems, k, q, base, seed, target, w, q)
                    cells.append((q, coarse(base)[:, :, :1] + seed, coarse(target), w))
            ridge = problem.solution(example)
            torch.testing.assert_close(ridge, stored[coordinate], atol=3e-7, rtol=3e-4)
            least_squares, spectrum = problem.least_squares()
            for method, coefficient in (("ridge", ridge), ("least_squares", least_squares)):
                arm = f"{coordinate}_{method}"
                error = verify_objective(cells, k, coefficient, problem)
                diagnostics.append(dict(fold=fold, medium=medium, arm=arm, width=problem.width,
                                        retained_rank=len(spectrum), max_eigenvalue=spectrum[-1].item(),
                                        min_retained_eigenvalue=spectrum[0].item(),
                                        coefficient_norm=coefficient.norm().item(),
                                        fit_coarse_excluding_seed_mse=error,
                                        unforced_mse=(problem.power / problem.mass).item()))
                saved = pd.DataFrame({"weight": coefficient.flatten().cpu().numpy()})
                coefficients.append(saved.assign(fold=fold, medium=medium, arm=arm, index=saved.index))
                solutions[arm] = coefficient
        by_medium[medium] = solutions
    return kernels, by_medium, diagnostics, coefficients


def verify_objective(cells, kernel, weight, problem):
    square = kernel.new_zeros((), dtype=torch.float64)
    for query, start, target, w in cells:
        action = apply(query.double(), weight.double())
        issued = recursive(kernel.double(), start.double(), action)
        errors = (issued[:, :, 1:] - target[:, :, 1:].double()).square()
        square += (errors.sum((1, 2, 3, 4)) * w.double().square()).sum()
    measured = square / problem.mass
    torch.testing.assert_close(measured, problem.evaluate(weight), atol=2e-8, rtol=2e-5)
    return measured.item()


def emitted_forecasts(data, initial, support, meta, origin, kernels, models):
    result = {arm: torch.empty_like(data.anchor) for arm in ARMS}
    for (medium, rate), rows in meta.groupby(["medium", "rate"]):
        ids = rows.index.tolist()
        obs = coarse(origin[ids])
        k = kernels[medium]
        for phase in phases(rate):
            q = feature_field(data, ids, support, "signed", phase)
            field = data.anchor[ids][:, :, phase]
            base = coarse(field)
            seed = initial[ids][:, :, phase][:, :, :1]
            for coordinate in RIDGE:
                speed = base - obs if coordinate == "centered" else base
                start = speed[:, :, :1] + seed
                for method in ("ridge", "least_squares"):
                    arm = f"{coordinate}_{method}"
                    weight = models[medium][arm]
                    if method == "ridge":
                        path = recursive(k, start, apply(q, weight))
                    else:
                        path = recursive(k.double(), start.double(), apply(q.double(), weight)).to(base)
                    result[arm][ids, :, phase] = field + expand(path - speed)
    return result


@torch.inference_mode()
def run():
    OUT.mkdir(exist_ok=True)
    old = checked(PRIOR, "weights.csv.gz")
    centered = checked(CENTERED_FIT, "weights.csv.gz")
    reference_points = checked(CENTERED_FIT, "physical_leads.csv.gz")
    initial_run = DRIVEN / "42_240"
    native = checked(initial_run, "physical_leads.csv.gz").query('arm in ["native", "simple_refit", "pure_history"]')
    roster = checked(EDGE / "42", "roster.csv.gz")
    source, archive = MatchedWindows(), HiddenArchive()
    plans = [verify(x) for x in (COVERAGE, BASIS, EXPERTS, AUX)]
    baseline, ids = reference_receipts()
    combo = weights()
    definition = dict(code=sha_file(__file__), protocol=sha_file(ROOT / "CONDITIONING_PROTOCOL.md"),
                      archive=sha_file(RECORD / "receipt.json"), source=source.provenance,
                      centered=sha_file(CENTERED_FIT / "receipt.json"), baseline=ids,
                      initial=sha_file(initial_run / "receipt.json"), relative_gram_threshold=THRESHOLD)
    write(OUT / "definition.json", definition)
    leads, source_risk, condition, coefficient = [], [], [], []
    for fold in range(len(FOLDS)):
        bank = Fold(fold, source.fold(fold))
        training, target, _, panels = batches(bank, archive, fold, *plans[:3])
        strong = FrozenReference(fold, baseline)
        short = auxiliary(fold, plans[3])["forward"]
        legal, meta = training_inputs(bank, fold, archive, training, target, strong.replay(training)[1], combo, short)
        x = source_observation(bank, roster.query('split=="source" and fold==@fold'), meta)
        sample = compute(short, x, x.new_tensor(meta.rate.to_numpy()))
        init = restore(initial_run / str(fold) / "driven_recurrent", 240)
        initial = coarse(predict(init, legal, "driven_recurrent")[1])
        origin = x[:, :, -1:]
        kernels, models, stats, coefs = fit(legal, target, initial, sample, meta, origin, old, centered, fold)
        condition.extend(stats)
        coefficient.extend(coefs)
        points = emitted_forecasts(legal, initial, sample, meta, origin, kernels, models)
        source_risk.extend(score_source(meta, points, legal.anchor, target, fold))
        del points
        for panel, packet, expert in panels:
            if panel.scope not in SCOPES:
                continue
            strong_point = expert if panel.scope == SCOPES[0] else strong.replay(packet)[1]
            legal, _, rows = evaluation_inputs(panel, packet, fold, strong_point, combo, archive, short)
            x = panel.data["x"]
            assert 2 * check_pair(x, panel.data["y"], rows) == len(rows)
            sample = compute(short, x, x.new_tensor(rows.rate.to_numpy()))
            initial = coarse(predict(init, legal, "driven_recurrent")[1])
            points = emitted_forecasts(legal, initial, sample, rows, x[:, :, -1:], kernels, models)
            for arm, estimate in points.items():
                records(leads, panel, fold, arm, 1, 42, estimate.cpu())
        print(f"Fold {fold}: saved quadratically verified unregularized fits.", flush=True)
    scores = with_columns(pd.DataFrame(leads))
    for coordinate, reference in RIDGE.items():
        anchor_parity(scores, reference_points, f"{coordinate}_ridge", reference)
    active = pd.concat((scores, reference_points, native), ignore_index=True)
    comparisons = [(arm, ref) for arm in ARMS if arm.endswith("least_squares")
                   for ref in (arm.replace("least_squares", "ridge"), BASE, "readout_direct",
                               "rollout_residual", "native", "simple_refit", "pure_history")]
    summary = fit_scores(active, comparisons, (1,))
    for data, file in ((scores, "physical_leads"), (pd.concat(source_risk), "source_mse"),
                       (pd.concat(coefficient), "weights")):
        data.to_csv(OUT / f"{file}.csv.gz", index=False, compression=GZIP)
    summary.to_csv(OUT / "paired.csv", index=False)
    pd.DataFrame(condition).to_csv(OUT / "condition.csv", index=False)
    save_receipt(OUT, "receipt.json", definition=sha_file(OUT / "definition.json"),
                 ridge_replay_verified=True, objective_matches_inference=True,
                 new_native_denoises=0, new_confirmation_opened=0)
    print(summary.query('view=="full" and rate==0 and metric=="mse"')[
        ["scope", "arm", "reference", "effect_pct", "group_lo", "group_hi"]].round(4).to_string(index=False))


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
