"""Test which observed response diagnostics recover a usable signed coefficient."""
from pathlib import Path

import pandas as pd
import torch
from torch.nn import functional as F

from acquire_poitiers import sha_file
from data_band import MatchedWindows
from fit_episode import FITS, strategy
from fit_horizon_state import save_receipt
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from hidden_cache import HiddenArchive, RECORD, tensor_keys
from medium_matching import matched_ids
from probe_directions import BOUND, Ridge, obs_features, pack
from response_reliability import evidence, local_response
from ridge_data import FOLDS
from score_external import GZIP
from stage_geometry import coefficients, reconstruct, stitch
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
BANKS = ("terminal_modes", "history_modes")
COVARIATES = ("plain", "signed", "absolute", "rotated")


def details(x):
    error, predicted, base = local_response(x.episode.outcomes)
    common = obs_features(x)["signed"]
    result = {"plain": common}
    for arm in COVARIATES[1:]:
        grade = evidence(error, predicted, base, "response_" + arm)
        extra = F.avg_pool3d(grade, (1, 2, 2)).flatten(1, 2).permute(0, 2, 3, 1)
        result[arm] = torch.cat((common, extra[:, None].expand(-1, 5, -1, -1, -1)), dim=-1)
    grade = evidence(error, predicted, base, "response_signed")
    truth = error[..., 1]
    persistence = error[..., 0]
    risk = torch.stack((truth.square(), (truth-predicted).square(), (truth-persistence).square()), dim=1)
    quality = F.avg_pool3d(grade[:, 6:7], (3,2,2))[:, 0, 0]
    return result, quality, risk


def analyze_strata(rows, meta, p, fold, bank, coef, exact, cutoff, grade):
    label = torch.bucketize(grade.contiguous(), cutoff).unsqueeze(1)
    signals = torch.stack((coef.square().mean(-1), (2*coef*exact).mean(-1),
                           exact.square().mean(-1), (coef-exact).square().mean(-1)), dim=1)
    for j in range(3):
        take = (label == j).expand_as(coef[..., 0])
        count = take.flatten(1).sum(dim=1)
        sums = (signals*take[:, None]).flatten(2).sum(dim=-1)
        for m, n, value in zip(meta, count.cpu().tolist(), sums.cpu().tolist()):
            rows.append(dict(**m, scope=p.scope, fold=fold, bank=bank, stratum=j, blocks=n,
                             energy=value[0], alignment=value[1], oracle=value[2], coefficient_mse=value[3]))


@torch.inference_mode()
def run():
    role, seed = "measured", 42
    bank, archive = MatchedWindows(), HiddenArchive()
    paths = ROOT / "probe"
    paths.mkdir(exist_ok=True)
    history = FITS / f"{role}_prefix_{seed}_480"
    all_scores, strata, support, utility = [], [], [], []
    for fold in range(len(FOLDS)):
        a, b, panels, match, _, cutoff, *_ = bank.fold(fold)
        ids = matched_ids(match, len(a.data["rows"]))["measured"]
        anchor, proxy = strategy(role, fold, seed, cutoff)
        x = pack(a, ids, archive, anchor, proxy)
        train_field = a.data["y"][ids] - x.anchor
        fields, grade, _ = details(x)
        boundary = torch.quantile(grade.float().flatten(), grade.new_tensor((1/3, 2/3)))
        names = a.data["rows"].iloc[ids].file
        group_weights = train_field.new_tensor(1/names.map(names.value_counts()).to_numpy())
        weights = group_weights[:, None, None, None]*x.mask
        rate = train_field.new_tensor(a.data["rows"].iloc[ids].rate.to_numpy())
        fits = {}
        for mode in BANKS:
            target = coefficients(x.banks[mode], train_field)
            for arm in COVARIATES:
                for q in (1, 2):
                    pick = rate == q
                    fits[mode, arm, q] = Ridge(fields[arm][pick], target[pick], weights[pick])
        seen = set(tensor_keys(a.data["x"][ids]))
        for p in panels:
            assert seen.isdisjoint(tensor_keys(p.data["x"]))
            v = pack(p, slice(None), archive, anchor, proxy)
            raw = p.data["y"] - v.anchor
            rates = raw.new_tensor(p.data["rows"].rate.to_numpy())
            observed, grade, proof = details(v)
            rows = p.data["rows"][["file","group","boundary","rate"]].to_dict("records")
            score = proof.mean((2,4,5))
            for m, window in zip(rows, score.tolist()):
                support.extend(dict(**m, scope=p.scope, fold=fold, cut=j, blank=w[0], response=w[1],
                                    persistence=w[2], lower=boundary[0].item(), upper=boundary[1].item())
                               for j,w in zip((4,6,8), zip(*window)))
            records(all_scores, p, fold, "response_anchor", 0, seed, v.anchor.cpu())
            for mode in BANKS:
                basis = v.banks[mode]
                true = coefficients(basis, raw)
                d = reconstruct(basis, true.clamp(-BOUND, BOUND))
                records(all_scores, p, fold, "probe_oracle_" + mode, 0, seed, (v.anchor + d).cpu())
                for arm in COVARIATES:
                    coef = torch.zeros_like(true)
                    for q in (1, 2):
                        keep = rates == q
                        coef[keep] = fits[mode, arm, q](observed[arm][keep])
                    coef *= v.mask[..., None]
                    d = reconstruct(basis, coef)
                    triple = torch.stack(tuple(e.mean((1,2,3,4)) for e in
                                               (raw.square(), (raw-d).square(), d.square(), 2*raw*d)), dim=1)
                    torch.testing.assert_close(triple[:, 1], triple[:, 0] - triple[:, 3] + triple[:, 2],
                                               atol=2e-8, rtol=1e-5)
                    for m, line in zip(rows, triple.tolist()):
                        utility.append(dict(**m, arm=arm, bank=mode, scope=p.scope, fold=fold,
                                            base=line[0], mse=line[1], energy=line[2], alignment=line[3]))
                    if arm == "plain":
                        analyze_strata(strata, rows, p, fold, mode, coef, true, boundary, grade)
                    records(all_scores, p, fold, f"probe_{arm}_{mode}", 0, seed, (v.anchor+d).cpu())
        print("Matched probe and held-cutoff assessment", fold, flush=True)
    data = with_columns(pd.DataFrame(all_scores))
    key = ["scope", "file", "boundary", "rate", "arm", "seed"]
    assert not data.duplicated(key+["lead"]).any() and data.groupby(key).lead.nunique().eq(20).all()
    data.to_csv(paths / "physical_leads.csv.gz", index=False, compression=GZIP)
    pd.DataFrame(strata).to_csv(paths / "fixed_direction_strata.csv.gz", index=False, compression=GZIP)
    pd.DataFrame(support).to_csv(paths / "observed_late_error.csv", index=False)
    pd.DataFrame(utility).to_csv(paths / "utility.csv.gz", index=False, compression=GZIP)
    save_receipt(paths, "receipt.json", code=sha_file(__file__), model=sha_file(ROOT / "response_reliability.py"),
                 anchor=sha_file(history / "receipt.json"), source=bank.provenance, native=sha_file(RECORD / "receipt.json"),
                 new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
