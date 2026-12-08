"""Separate state recovery from the residence time of an already known residual direction."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file
from data_band import MatchedWindows
from dictionary_ceiling import inner, subtract
from dictionary_head import EPS, energy, expand, normalized_fixed, unit
from fit_dictionary import BASIS, COVERAGE, EXPERTS, ROOT, batches
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_predictor_span import project
from hidden_cache import HiddenArchive
from physical_scores import fit_scores
from ridge_data import FOLDS
from score_external import GZIP
from train_prefix import configure

ORDER = ("lag1", "lag4", "first", "other_window")


def donors(rows):
    """Match cadence and require a different observed boundary and original file."""
    index = np.arange(len(rows))
    result = np.full(len(rows), -1, dtype=np.int64)
    files = rows.file.to_numpy()
    leads = rows.boundary.to_numpy()
    for _, positions in rows.groupby("rate").indices.items():
        for i in positions:
            available = positions[(files[positions] != files[i]) & (leads[positions] != leads[i])]
            if len(available):
                result[i] = available[np.searchsorted(available, i) % len(available)]
    assert ((result < 0) | (result != index)).all()
    return result


@torch.inference_mode()
def geometry(item, y, issued, owner):
    data = item.base.fine.data
    anchor = data.centers[:, 0]
    correction = item.action
    residual = (y - issued).double()
    fields = {f"{prefix}_{name}": [] for name in ORDER for prefix in ("fixed", "true_angle")}
    stats = {name: [] for name in ORDER}
    for i in torch.arange(len(item), device=y.device).split(8):
        r = residual[i]
        initial = correction[i].double()
        e = (y[i] - anchor[i]).double()
        direction = data.direction[i].double()
        native = (data.native[i] - data.centers[i, 1]).double()
        donor = owner[i]
        available = (donor >= 0)[:, None, None, None, None]
        past = {f"lag{k}": torch.cat((torch.zeros_like(r[:, :, :k]), r[:, :, :-k]), dim=2)
                for k in (1, 4)}
        past["first"] = torch.cat((torch.zeros_like(r[:, :, :1]), r[:, :, :1].expand_as(r[:, :, 1:])), dim=2)
        wrong = torch.where(available, residual[donor.clamp_min(0)], 0)
        past["other_window"] = torch.cat((torch.zeros_like(wrong[:, :, :1]), wrong[:, :, :-1]), dim=2)
        axis = unit(initial)
        actual = subtract(project(e, direction, native), axis)
        axial = expand(inner(e, axis).clamp_min(0))*axis
        for name, old in past.items():
            potential = subtract(project(old, direction, native), axis)
            q = unit(potential)
            raw = inner(e, q)
            valid = (energy(initial) > EPS) & (energy(potential) > EPS)
            toward = axial+expand(raw.clamp_min(0))*q
            angle_patch = energy(toward)
            best = toward*expand((energy(initial)/angle_patch.clamp_min(EPS)).sqrt())
            better = energy(e-best) < energy(e-initial)
            best = torch.where(expand(valid & (angle_patch > EPS) & better), best, initial)
            fixed = torch.where(expand(valid), normalized_fixed(initial+.25*potential, initial), initial)
            for prefix, update in (("fixed", fixed), ("true_angle", best)):
                fields[f"{prefix}_{name}"].append((anchor[i]+update.to(anchor)).cpu())
            cosine = inner(unit(actual), q)
            num = torch.where(valid, cosine*energy(actual), 0).sum((1, 3, 4))
            den = torch.where(valid, energy(actual), 0).sum((1, 3, 4))
            stats[name].append(torch.stack((num, den), dim=-1).cpu())
    return {name: torch.cat(values) for name, values in fields.items()}, {
        name: torch.cat(values).numpy() for name, values in stats.items()}


def run():
    out = ROOT / "temporal_diagnostics"
    out.mkdir(exist_ok=True)
    bank, archive = MatchedWindows(), HiddenArchive()
    coverage, basis, experts = map(verify, (COVERAGE, BASIS, EXPERTS))
    raw, cosine, match = [], [], []
    for fold in range(len(FOLDS)):
        _, _, _, held = batches(bank, archive, fold, coverage, basis, experts)
        for panel, item, issued in held:
            rows = panel.data["rows"].reset_index(drop=True)
            donor = donors(rows)
            ordered = rows.iloc[donor.clip(min=0)].reset_index(drop=True)
            meta = rows[["file", "group", "rate", "boundary"]].copy()
            meta = meta.assign(scope=panel.scope, fold=fold)
            match.append(meta.assign(donor_file=ordered.file.where(donor >= 0),
                                     donor_boundary=ordered.boundary.where(donor >= 0)))
            fields, stats = geometry(item, panel.data["y"], issued, issued.new_tensor(donor, dtype=torch.long))
            for name, values in {"issued": issued.cpu(), **fields}.items():
                records(raw, panel, fold, name, 0, 42, values)
            base = meta.loc[meta.index.repeat(20)].reset_index(drop=True).assign(
                lead=np.tile(np.arange(1, 21), len(meta)))
            for name, values in stats.items():
                score = values.reshape(-1, 2)
                cosine.append(base.assign(arm=name, weighted_alignment=score[:, 0], energy=score[:, 1]))
        print(f"Temporal direction diagnostic fold {fold} complete", flush=True)
    observed = with_columns(pd.DataFrame(raw))
    observed.to_csv(out / "physical_leads.csv.gz", index=False, compression=GZIP)
    pd.concat(cosine, ignore_index=True).to_csv(out / "direction_cosine.csv.gz", index=False, compression=GZIP)
    pd.concat(match, ignore_index=True).to_csv(out / "cross_window_donors.csv", index=False)
    pairs = [(name, "issued") for name in set(observed.arm)-{"issued"}]
    pairs += [(f"{prefix}_{a}", f"{prefix}_first") for prefix in ("fixed", "true_angle") for a in ("lag1", "lag4")]
    paired = fit_scores(observed, sorted(pairs), [0])
    paired.to_csv(out / "paired.csv", index=False)
    save_receipt(out, "receipt.json", code=sha_file(Path(__file__)), protocol=sha_file(ROOT / "TEMPORAL_DIAGNOSTIC.md"),
                 source=bank.provenance, prior=sha_file(EXPERTS / "receipt.json"), truth_assisted=True,
                 new_native_denoises=0, new_confirmation_opened=0)
    print(paired.query("view=='full' and rate==0 and metric=='mse' and reference=='issued'")[
        ["scope", "arm", "effect_pct", "group_lo", "group_hi"]].round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
