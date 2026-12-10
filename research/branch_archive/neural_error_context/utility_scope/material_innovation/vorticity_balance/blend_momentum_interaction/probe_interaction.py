"""Attribute the resolved blend momentum and screen its independent physical reach."""

from fit_driven import BASE, OUT as DRIVEN, evaluation_inputs, training_inputs

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from boundary_edges import Fold
from data_band import MatchedWindows
from edge_state import expand
from episode_model import coarse
from fit_age_probe import source_observation
from fit_dictionary import BASIS, COVERAGE, EXPERTS, batches
from fit_edges import OUT as EDGE, source_records
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pairs import AUX, auxiliary
from frozen_blend import PREVIOUS as BLEND, weights
from frozen_reference import FrozenReference, reference_receipts
from hidden_cache import RECORD, HiddenArchive
from interaction import EXTRAS, PAIR, SINGLES, momentum_directions
from medium_matching import matched_ids
from observed_balance import grid
from physical_fields import KEYS, SCOPES, geometry
from physical_scores import fit_scores
from probe_flux_direction import block, inner, ungroup
from probe_resolved_match import OUT as RESOLVED
from regime_data import HISTORY
from register_prospective_band import metarows
from reserve_panel import canon
from ridge_data import FOLDS
from score_actual_transfer import anchor_parity
from score_components import checked
from score_external import GZIP
from source_geometry import inventory
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "audit"
SOURCE = ROOT / "source_axes"


def source_geometry(roster):
    SOURCE.mkdir(exist_ok=True)
    scope = {"piv": "real", "cfd": "numerical"}
    auditable, identity = inventory()
    if (SOURCE / "receipt.json").exists():
        previous = verify(SOURCE)
        saved = checked(SOURCE, "source_grids.csv")
        requested = set(roster[["medium", "file"]].itertuples(index=False, name=None))
        assert requested == set(saved[["medium", "file"]].itertuples(index=False, name=None))
        assert previous["registration"] == identity and previous["velocity_values_read"] == 0
        return saved
    axis_records, fetched = [], 0
    for medium, rows in roster.groupby("medium"):
        method = scope[medium]
        catalogue = None
        for file in sorted(rows.file.unique()):
            stored = auditable.get((method, file))
            if stored:
                coordinate = stored["coordinate_audit"]
            else:
                if catalogue is None:
                    catalogue = metarows("controlled_cylinder", method)
                stored = catalogue[canon(file)]
                assert stored["file"] == file
                coordinate = grid(stored)
                fetched += 1
            assert coordinate["file"] == file and np.isclose(stored["dt"], .02, atol=2e-6)
            dx = coordinate["raw_dx"] * coordinate["w"] / 64
            dy = coordinate["raw_dy"] * coordinate["h"] / 32
            assert dx > 0 and dy > 0
            axis_records.append(dict(medium=medium, file=file, dx_m=dx, dy_m=dy,
                                     x_sha=coordinate["x_sha"], y_sha=coordinate["y_sha"],
                                     time_sha=stored["time_sha256"]))
    registry = pd.DataFrame(axis_records)
    registry.to_csv(SOURCE / "source_grids.csv", index=False)
    save_receipt(SOURCE, "receipt.json", coordinate_only_archive_reads=fetched,
                 velocity_values_read=0, registration=identity, code=sha_file(__file__),
                 new_native_denoises=0, new_confirmation_opened=0)
    return registry


def source_fields(state, features, train, numerical, meta, roster):
    x = source_observation(state, roster, meta)
    measured, cfd, _, matches, *_ = state.data
    size = len(measured.data["rows"])
    indices = matched_ids(matches, size)
    splits = ((measured, indices["measured"]), (cfd, [i-size for i in indices["numerical"]]))
    b, h = [torch.cat([panel.data["refs"][name][ix] for panel, ix in splits])
            for name in ("native", HISTORY)]
    point = train.base.fine.data.centers[:, 0] + train.action
    expert = torch.where(torch.as_tensor(meta.medium.eq("piv").to_numpy(), device=x.device)[:, None, None, None, None],
                         point, numerical)
    return x, b, h, expert, features.anchor


def forecasts(y, anchor, directions):
    single, endpoint, extra, diagnostics = directions
    target = block(coarse(y.double()-anchor.double()))

    def component(direction):
        return inner(target, direction) * direction

    actions = {name: component(direction) for name, direction in single.items()}
    paired = sum(component(direction) for direction in endpoint)
    actions[PAIR] = paired
    actions.update({name: paired+component(direction) for name, direction in extra.items()})
    points = {name: (anchor.double()+expand(ungroup(action))).float() for name, action in actions.items()}
    return {BASE: anchor, **points}, diagnostics


def physical_source(state, packet, y, numerical, fold, short, archive,
                    weights_, roster, grids, physical, inventory_rows):
    data, meta = training_inputs(state, fold, archive, packet, y, numerical, weights_, short)
    fields = source_fields(state, data, packet, numerical, meta, roster)
    info = meta.merge(grids, on=["file", "medium"], how="left", sort=False, validate="many_to_one")
    assert info[["dx_m", "dy_m"]].notna().all().all()
    assert info.input_sha256.tolist() == meta.input_sha256.tolist()
    info = info.assign(actual_dt_s=info.rate*.02)
    points, diagnostic = forecasts(y, data.anchor, momentum_directions(info, weights_, *fields))
    for name, point in points.items():
        physical.append(source_records(meta, point, y, data.anchor, name, 0 if name==BASE else 1))
    inventory_rows.append(meta[KEYS].assign(split="source", medium=info.medium, **diagnostic))
    return meta


def held_fields(held, items, e, fold, archive, short, blend, geometry_rows, source_meta, raw, inventory_rows):
    case, issued, rows = evaluation_inputs(held, items, fold, e, blend, archive, short)
    assert set(rows.input_sha256).isdisjoint(source_meta.input_sha256)
    info = rows.merge(geometry_rows, on=KEYS, how="left", sort=False,
                      validate="one_to_one", suffixes=("", "_grid"))
    assert info[["dx_m", "dy_m", "actual_dt_s"]].notna().all().all()
    assert len(info)==len(rows) and info[KEYS].equals(rows[KEYS])
    available = held.data["refs"]
    fields = (held.data["x"], available["native"], issued["pure_history"], issued["dipred_expert"], case.anchor)
    points, diagnostic = forecasts(held.data["y"], case.anchor, momentum_directions(info, blend, *fields))
    for name, point in points.items():
        records(raw, held, fold, name, 0 if name==BASE else 1, 42, point.cpu())
    inventory_rows.append(info[KEYS].assign(split="held", medium=info.medium, **diagnostic))


def source_summary(frame):
    index = ["medium", "fold", "rate", "file", "arm"]
    totals = frame.groupby(index).mse.mean().unstack("arm")
    targets = ((a, BASE) for a in (*SINGLES, PAIR))
    pairs = (*targets, ("blend_momentum", "linear_momentum"), *((arm, PAIR) for arm in EXTRAS))
    computed = []
    for arm, ref in pairs:
        diff = 100*(1-totals[arm]/totals[ref])
        view = diff.groupby(["medium", "fold", "rate"]).mean().groupby(["medium", "rate"]).mean()
        computed.append(view.rename("effect_pct").reset_index().assign(arm=arm, reference=ref))
    return pd.concat(computed, ignore_index=True)


@torch.inference_mode()
def run():
    OUT.mkdir(exist_ok=True)
    anchors = checked(DRIVEN / "42_240", "physical_leads.csv.gz")
    prior = checked(RESOLVED, "physical_leads.csv.gz")
    archive, bank = HiddenArchive(), MatchedWindows()
    metadata, _, geometry_identity = geometry()
    coverage, basis, experts, aux = [verify(p) for p in (COVERAGE, BASIS, EXPERTS, AUX)]
    reference, models = reference_receipts()
    blend = weights()
    roster = checked(EDGE/"42", "roster.csv.gz").query('split=="source"')
    grids = source_geometry(roster)
    write(OUT / "definition.json", dict(
        code=sha_file(__file__), operator=sha_file(ROOT/"interaction.py"), protocol=sha_file(ROOT/"PROTOCOL.md"),
        grids=sha_file(SOURCE/"receipt.json"), held_geometry=geometry_identity, models=models,
        data=bank.provenance, issue_cache=sha_file(RECORD/"receipt.json"), blend=sha_file(BLEND/"receipt.json"),
    ))
    held_scores, training, provenance = [], [], []
    for fold in range(len(FOLDS)):
        state = Fold(fold, bank.fold(fold))
        packet, target, _, held = batches(state, archive, fold, coverage, basis, experts)
        ref = FrozenReference(fold, reference)
        short = auxiliary(fold, aux)["forward"]
        source_meta = physical_source(state, packet, target, ref.replay(packet)[1], fold, short, archive,
                                      blend, roster[roster.fold.eq(fold)], grids,
                                      training, provenance)
        for panel, items, observed_expert in held:
            if panel.scope not in SCOPES:
                continue
            expert = observed_expert if panel.scope == SCOPES[0] else ref.replay(items)[1]
            held_fields(panel, items, expert, fold, archive, short, blend,
                        metadata[panel.scope], source_meta, held_scores, provenance)
        print(f"Fold {fold}: source and held momentum identities checked.", flush=True)
    physical = with_columns(pd.DataFrame(held_scores))
    anchor_parity(physical, anchors, BASE, BASE)
    anchor_parity(physical, prior, "blend_momentum", "blend_resolved_signed")
    anchor_parity(physical, prior, "history_momentum", "history_resolved_signed")
    targets = [(name, BASE) for name in (*SINGLES, PAIR, *EXTRAS)]
    targets += [(x, y) for x in ("blend_momentum", "linear_momentum") for y in ("expert_momentum", "history_momentum")]
    targets += [("blend_momentum", "linear_momentum")]
    targets += [(arm, PAIR) for arm in EXTRAS]
    targets += [(EXTRAS[0], arm) for arm in EXTRAS[1:]]
    scores = fit_scores(physical, targets, (1,))
    scores.to_csv(OUT/"paired.csv", index=False)
    source = pd.concat(training, ignore_index=True)
    source.to_csv(OUT/"source_mse.csv.gz", index=False, compression=GZIP)
    source_summary(source).to_csv(OUT/"source_summary.csv", index=False)
    physical.to_csv(OUT/"physical_leads.csv.gz", index=False, compression=GZIP)
    basis = pd.concat(provenance, ignore_index=True)
    basis.to_csv(OUT/"basis_energy.csv.gz", index=False, compression=GZIP)
    save_receipt(OUT, "receipt.json", definition=sha_file(OUT/"definition.json"), truth_only_oracle=True,
                 shared_rank_verified=True, new_native_denoises=0, new_confirmation_opened=0)
    print(scores.query('view=="full" and metric=="mse" and rate==0')[
        ["scope", "arm", "reference", "effect_pct", "group_lo", "group_hi"]].round(5).to_string(index=False))


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
